//! Play signals on an audio device, and play while recording for measurements.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use audio_host::{
    AudioBackend, AudioBlock, AudioBlockMut, AudioHost, BlockMut, Config, MAX_NUM_FRAMES,
    StreamError, StreamStatus,
};

use crate::signal::TimeSignal;
use crate::signal::measure::{
    LiveConfig, LiveReader, LiveSnapshot, LiveWriter, RecordError, Sequence, SequenceConfig, Step,
    live_channel,
};

#[derive(Debug, thiserror::Error)]
pub enum PlaybackError {
    #[error(transparent)]
    Record(#[from] RecordError),
    #[error(transparent)]
    Host(#[from] audio_host::Error),
    #[error("Audio devices need a whole-number sample rate, got {0} Hz")]
    FractionalSampleRate(f64),
    #[error("{0} dropouts while recording, the recording has gaps")]
    Dropouts(u64),
    #[error(transparent)]
    Stream(#[from] StreamError),
    #[error("The audio device stopped calling back before the recording finished")]
    Timeout,
    #[error("The recording was stopped")]
    Cancelled,
}

/// Which devices to use and how to open the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceConfig {
    /// Input device name, `None` for the system default. An exact match wins, otherwise the
    /// first device whose name contains it.
    pub input_device: Option<String>,
    /// Output device name, `None` for the system default. Matched like `input_device`.
    pub output_device: Option<String>,
    /// Requested block size. The device may use another one.
    pub num_frames: usize,
    /// Input latency that the cpal backend adds to duplex streams to absorb timing differences
    /// between input and output. Lower values can cause dropouts.
    pub duplex_latency_ms: u32,
    /// How long [`play_and_record`] runs the stream silently before the measurement starts.
    /// Devices often drop out while they start up; dropouts during this time are ignored.
    pub settle: Duration,
    /// How often [`play_and_record`] tries the measurement before it gives up on dropouts.
    /// At least one attempt is made.
    pub attempts: u32,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        let host = Config::default();
        Self {
            input_device: None,
            output_device: None,
            num_frames: host.num_frames,
            duplex_latency_ms: host.duplex_latency_ms,
            settle: Duration::from_millis(500),
            attempts: 3,
        }
    }
}

impl DeviceConfig {
    fn open(&self) -> Result<AudioHost, PlaybackError> {
        let mut host = AudioHost::new()?;
        if let Some(name) = &self.input_device {
            host.set_input(name)?;
        }
        if let Some(name) = &self.output_device {
            host.set_output(name)?;
        }
        Ok(host)
    }

    fn stream_config(
        &self,
        sample_rate: f64,
        num_input_channels: u16,
        num_output_channels: u16,
    ) -> Result<Config, PlaybackError> {
        Ok(Config::default()
            .with_input_channels(num_input_channels)
            .with_output_channels(num_output_channels)
            .with_sample_rate(whole_sample_rate(sample_rate)?)
            .with_num_frames(self.num_frames)
            .with_duplex_latency_ms(self.duplex_latency_ms))
    }
}

/// Calls `start` with `config`, and again with more channels if the device can't open so few:
/// some hosts (PipeWire) only open all channels of a device. The callback must cope with
/// channels it doesn't need.
fn start_with_enough_channels(
    mut config: Config,
    mut start: impl FnMut(Config) -> Result<(), audio_host::Error>,
) -> Result<(), audio_host::Error> {
    loop {
        match start(config.clone()) {
            Err(audio_host::Error::UnsupportedInputChannels { supported, .. })
                if supported > config.num_input_channels =>
            {
                config.num_input_channels = supported;
            }
            Err(audio_host::Error::UnsupportedOutputChannels { supported, .. })
                if supported > config.num_output_channels =>
            {
                config.num_output_channels = supported;
            }
            result => return result,
        }
    }
}

fn silence(output: &mut BlockMut<'_>) {
    for channel in 0..output.num_channels() {
        output.channel_iter_mut(channel).for_each(|s| *s = 0.0);
    }
}

fn whole_sample_rate(sample_rate: f64) -> Result<u32, PlaybackError> {
    if sample_rate.fract() != 0.0 || sample_rate < 1.0 || sample_rate > f64::from(u32::MAX) {
        return Err(PlaybackError::FractionalSampleRate(sample_rate));
    }
    Ok(sample_rate as u32)
}

/// Plays `steps` one after another and records `config.inputs` the whole time, in one duplex
/// stream. Returns one recording per step, with one channel per input. Blocks until done.
///
/// See [`Sequence`] for the timeline and how to measure several speakers. The stream runs at the
/// steps' sample rate; if the device can't, the backend's error is returned instead of
/// resampling.
///
/// A dropout during the measurement would leave a gap in the recording, so the measurement is
/// repeated, up to [`DeviceConfig::attempts`] times, before [`PlaybackError::Dropouts`] is
/// returned. Dropouts while the stream starts up ([`DeviceConfig::settle`]) are ignored.
///
/// A clipped recording is returned like any other. Check for it with
/// [`clipping_channels`](crate::signal::measure::clipping_channels).
///
/// ```no_run
/// use audio_lab::dsp::{DeconvolutionConfig, deconvolve};
/// use audio_lab::signal::measure::{SequenceConfig, Step};
/// use audio_lab::signal::playback::{DeviceConfig, play_and_record};
/// use audio_lab::signal::{SweepConfig, generate_sweep};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sweep = generate_sweep(1 << 18, 20.0..20_000.0, SweepConfig::default())?;
/// let steps = vec![Step::new(vec![0], sweep.clone())];
/// let recordings = play_and_record(steps, &SequenceConfig::default(), &DeviceConfig::default())?;
/// let impulse_response = deconvolve(&recordings[0], &sweep, &DeconvolutionConfig::default())?;
/// # Ok(())
/// # }
/// ```
pub fn play_and_record(
    steps: Vec<Step>,
    config: &SequenceConfig,
    device: &DeviceConfig,
) -> Result<Vec<TimeSignal>, PlaybackError> {
    play_and_record_cancellable(steps, config, device, &AtomicBool::new(false))
}

/// Like [`play_and_record`], but stops early with [`PlaybackError::Cancelled`] once `cancel`
/// is set, e.g. from another thread when the user stops the measurement. The stream is
/// stopped within a few tens of milliseconds, and no further attempt is made.
pub fn play_and_record_cancellable(
    steps: Vec<Step>,
    config: &SequenceConfig,
    device: &DeviceConfig,
    cancel: &AtomicBool,
) -> Result<Vec<TimeSignal>, PlaybackError> {
    // validated before opening a device
    let sequence = Sequence::new(steps.clone(), config)?;
    let stream_config = device.stream_config(
        sequence.sample_rate(),
        sequence.num_input_channels(),
        sequence.num_output_channels(),
    )?;

    let mut sequence = Some(sequence);
    let mut attempt = 1;
    loop {
        let next = match sequence.take() {
            Some(sequence) => sequence,
            None => Sequence::new(steps.clone(), config)?,
        };
        match record_once(next, stream_config.clone(), device, cancel) {
            Err(PlaybackError::Dropouts(_)) if attempt < device.attempts => attempt += 1,
            result => return result.map(Sequence::into_recordings),
        }
    }
}

/// One attempt of [`play_and_record`]: settles the stream, runs `sequence` and fails on
/// dropouts after the settling.
fn record_once(
    sequence: Sequence,
    stream_config: Config,
    device: &DeviceConfig,
    cancel: &AtomicBool,
) -> Result<Sequence, PlaybackError> {
    let duration = Duration::from_secs_f64(sequence.total_frames() as f64 / sequence.sample_rate());
    let mut host = device.open()?;

    // the callback outputs silence until it gets the sequence, and hands it back once it is done
    let mut channels = None;
    start_with_enough_channels(stream_config, |config| {
        let (start_tx, start_rx) = mpsc::sync_channel::<Sequence>(1);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        channels = Some((start_tx, done_rx));
        let mut running = None;
        host.start(config, move |input, mut output| {
            if running.is_none() {
                running = start_rx.try_recv().ok();
            }
            let Some(sequence) = running.as_mut() else {
                silence(&mut output);
                return;
            };
            sequence.process(&input, &mut output);
            if sequence.is_done() {
                let _ = done_tx.try_send(running.take());
            }
        })
    })?;
    let (start_tx, done_rx) = channels.expect("set when the stream started");

    // dropouts while the device starts up don't touch the recording. Counted before the
    // measurement starts, so a dropout right at the start counts rather than being missed.
    let settled = Instant::now() + device.settle;
    while Instant::now() < settled
        && host.status().error.is_none()
        && !cancel.load(Ordering::Relaxed)
    {
        std::thread::sleep(Duration::from_millis(10).min(settled - Instant::now()));
    }
    if cancel.load(Ordering::Relaxed) {
        host.stop()?;
        return Err(PlaybackError::Cancelled);
    }
    let xruns_before = host.status().xruns;
    // it can only fail if the stream is gone, which shows below
    let _ = start_tx.try_send(sequence);

    // a generous deadline: the device may start late, but a stuck stream must not hang forever
    let deadline = Instant::now() + duration * 2 + Duration::from_secs(5);
    let result = loop {
        match done_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Some(sequence)) => break Ok(sequence),
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                break Err(PlaybackError::Timeout);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::Relaxed) {
                    break Err(PlaybackError::Cancelled);
                }
                if let Some(error) = host.status().error {
                    break Err(error.into());
                }
                if Instant::now() > deadline {
                    break Err(PlaybackError::Timeout);
                }
            }
        }
    };
    let status = host.status();
    host.stop()?;

    let sequence = result?;
    let xruns = status.xruns.saturating_sub(xruns_before);
    if xruns > 0 {
        return Err(PlaybackError::Dropouts(xruns));
    }
    Ok(sequence)
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveSessionConfig {
    /// Input channels to record, one per mic.
    pub inputs: Vec<u16>,
    /// Output channels the source needs. The stream has more if the device can't open so few; the
    /// output block starts silent. E.g.
    /// [`NoiseSource::num_output_channels`](crate::signal::measure::NoiseSource::num_output_channels).
    pub num_output_channels: u16,
    pub sample_rate: f64,
    /// How much is kept for [`LiveSession::latest`]. Also how long the audio thread can run
    /// without `latest` being called before frames are dropped.
    pub history: Duration,
}

impl Default for LiveSessionConfig {
    fn default() -> Self {
        Self {
            inputs: vec![0],
            num_output_channels: 2,
            sample_rate: 48_000.0,
            history: Duration::from_secs(3),
        }
    }
}

/// Plays a source and records inputs and the source's reference continuously, e.g. pink noise
/// on several speakers for a live transfer function. Runs until [`stop`](Self::stop)ped or
/// dropped.
///
/// ```no_run
/// use audio_lab::dsp::{TransferFunctionConfig, transfer_function};
/// use audio_lab::signal::measure::{NoiseSource, NoiseSourceConfig};
/// use audio_lab::signal::playback::{DeviceConfig, LiveSession, LiveSessionConfig};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut noise = NoiseSource::new(&NoiseSourceConfig {
///     outputs: vec![0, 1],
///     ..Default::default()
/// })?;
/// let period = noise.period();
/// let config = LiveSessionConfig {
///     inputs: vec![0, 1],
///     num_output_channels: noise.num_output_channels(),
///     ..Default::default()
/// };
/// let mut session = LiveSession::start(
///     move |output, reference| noise.fill(output, reference),
///     &config,
///     &DeviceConfig::default(),
/// )?;
///
/// std::thread::sleep(std::time::Duration::from_secs(2));
/// let snapshot = session.latest(4 * period);
/// let tf_config = TransferFunctionConfig::default().with_segment_len(period);
/// let response = transfer_function(&snapshot.inputs, &snapshot.reference, &tf_config)?;
/// session.stop()?;
/// # Ok(())
/// # }
/// ```
pub struct LiveSession {
    host: AudioHost,
    reader: LiveReader,
}

impl LiveSession {
    /// Starts the stream. `source` runs on the audio thread for every block: it fills the
    /// output block and the reference (one sample per frame, the signal the measurement is
    /// relative to), see
    /// [`LiveWriter::process`](crate::signal::measure::LiveWriter::process). It must be real-time safe.
    pub fn start(
        source: impl FnMut(&mut BlockMut<'_>, &mut [f32]) + Send + 'static,
        config: &LiveSessionConfig,
        device: &DeviceConfig,
    ) -> Result<Self, PlaybackError> {
        let history = (config.history.as_secs_f64() * config.sample_rate).ceil() as usize;
        let (writer, reader) = live_channel(&LiveConfig {
            inputs: config.inputs.clone(),
            sample_rate: config.sample_rate,
            history,
            queue: history,
            max_block: MAX_NUM_FRAMES,
        })?;
        let stream_config = device.stream_config(
            config.sample_rate,
            writer.num_input_channels(),
            config.num_output_channels,
        )?;
        let mut host = device.open()?;
        // the callback gets the writer and the source once the stream has started: `start` may
        // take more than one attempt
        let mut start_tx = None;
        start_with_enough_channels(stream_config, |config| {
            let (tx, start_rx) = mpsc::sync_channel(1);
            start_tx = Some(tx);
            let mut running = None;
            host.start(config, move |input, mut output| {
                // also the channels the source doesn't know of
                silence(&mut output);
                if running.is_none() {
                    running = start_rx.try_recv().ok();
                }
                if let Some((writer, source)) = &mut running {
                    let writer: &mut LiveWriter = writer;
                    writer.process(&input, &mut output, source);
                }
            })
        })?;
        // it can only fail if the stream is gone, which `status` tells
        let _ = start_tx
            .expect("set when the stream started")
            .try_send((writer, source));
        Ok(Self { host, reader })
    }

    /// The most recent `num_frames` frames of every input and of the reference, or all that
    /// were recorded if fewer. Call it regularly, at least once per
    /// [`history`](LiveSessionConfig::history).
    pub fn latest(&mut self, num_frames: usize) -> LiveSnapshot {
        self.reader.latest(num_frames)
    }

    /// Frames lost because `latest` wasn't called often enough, since the start.
    pub fn dropped_frames(&self) -> u64 {
        self.reader.dropped_frames()
    }

    /// Whether the stream still runs, why it stopped and how many dropouts the device had.
    pub fn status(&self) -> StreamStatus {
        self.host.status()
    }

    pub fn stop(mut self) -> Result<(), PlaybackError> {
        self.host.stop()?;
        Ok(())
    }
}

pub fn play(signal: &TimeSignal) -> Result<(), audio_host::Error> {
    let num_output_channels = signal.num_channels() as u16;
    let sample_rate = signal.sample_rate().round() as u32;
    let num_frames = 512;
    let interleaved: Vec<f32> = signal.time_data().t().iter().map(|&s| s as f32).collect();
    let total_frames = signal.num_time_steps();
    let interleaved: Arc<[f32]> = interleaved.into();
    let mut host = AudioHost::new()?;
    let config = Config::default()
        .with_input_channels(0)
        .with_output_channels(num_output_channels)
        .with_sample_rate(sample_rate)
        .with_num_frames(num_frames);
    start_with_enough_channels(config, |config| {
        let interleaved = Arc::clone(&interleaved);
        let mut next_frame = 0usize;
        host.start(config, move |_input, mut output| {
            silence(&mut output);
            let num_channels = output.num_channels().min(num_output_channels);
            for frame in 0..output.num_frames() {
                let src_frame = next_frame;
                next_frame += 1;
                if src_frame >= total_frames {
                    continue;
                }
                for ch in 0..num_channels {
                    let src = src_frame * num_output_channels as usize + ch as usize;
                    *output.sample_mut(ch, frame) = interleaved[src];
                }
            }
        })
    })?;

    std::thread::sleep(Duration::from_secs_f64(
        signal.length_in_seconds() + num_frames as f64 / sample_rate as f64,
    ));
    host.stop()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a device that only opens exactly these channels answers.
    fn exactly(inputs: u16, outputs: u16) -> impl Fn(&Config) -> Result<(), audio_host::Error> {
        move |config| {
            if config.num_input_channels != inputs {
                Err(audio_host::Error::UnsupportedInputChannels {
                    requested: config.num_input_channels,
                    supported: inputs,
                })
            } else if config.num_output_channels != outputs {
                Err(audio_host::Error::UnsupportedOutputChannels {
                    requested: config.num_output_channels,
                    supported: outputs,
                })
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn opens_all_channels_if_the_device_needs_it() {
        let config = |inputs, outputs| {
            Config::default()
                .with_input_channels(inputs)
                .with_output_channels(outputs)
        };
        let device = exactly(4, 2);
        let mut tried = Vec::new();
        let mut open = |inputs, outputs| {
            tried.clear();
            let result = start_with_enough_channels(config(inputs, outputs), |config| {
                tried.push((config.num_input_channels, config.num_output_channels));
                device(&config)
            });
            (result.is_ok(), tried.clone())
        };
        assert_eq!(open(1, 1), (true, vec![(1, 1), (4, 1), (4, 2)]));
        assert_eq!(open(4, 2), (true, vec![(4, 2)]));
        // more than the device has stays an error
        assert_eq!(open(5, 2), (false, vec![(5, 2)]));
        assert_eq!(open(1, 3), (false, vec![(1, 3), (4, 3)]));
        // no device at all
        let none = exactly(0, 0);
        assert!(start_with_enough_channels(config(1, 1), |config| none(&config)).is_err());
    }

    #[test]
    #[ignore]
    fn play_audio() {
        use std::f64::consts::TAU;

        let sample_rate = 48_000.0;
        let seconds = 2.0;
        let num_time_steps = (sample_rate * seconds) as usize;
        let frequency = 440.0;

        let data = ndarray::Array2::from_shape_fn((2, num_time_steps), |(_, frame)| {
            let t = frame as f64 / sample_rate;
            0.2 * (TAU * frequency * t).sin()
        });

        let signal = TimeSignal::new(data, sample_rate).unwrap();
        play(&signal).unwrap();
    }

    /// Needs a device with a loopback (output 0 wired to input 0) or a speaker and mic.
    #[test]
    #[ignore]
    fn play_and_record_a_sweep() {
        use crate::dsp::{DeconvolutionConfig, deconvolve};
        use crate::signal::{SweepConfig, generate_sweep};

        let sweep = generate_sweep(1 << 16, 20.0..20_000.0, SweepConfig::default()).unwrap();
        let steps = vec![Step::new(vec![0], sweep.clone())];
        let recordings =
            play_and_record(steps, &SequenceConfig::default(), &DeviceConfig::default()).unwrap();
        assert_eq!(recordings.len(), 1);
        assert_eq!(
            recordings[0].num_time_steps(),
            sweep.num_time_steps() + 48_000
        );
        let ir = deconvolve(&recordings[0], &sweep, &DeconvolutionConfig::default()).unwrap();
        println!("{ir}");
    }

    /// Needs a device with a loopback (output 0 wired to input 0) or a speaker and mic.
    #[test]
    #[ignore]
    fn live_session_records_noise() {
        use crate::signal::measure::{NoiseSource, NoiseSourceConfig};

        let mut noise = NoiseSource::new(&NoiseSourceConfig::default()).unwrap();
        let period = noise.period();
        let config = LiveSessionConfig {
            num_output_channels: noise.num_output_channels(),
            ..Default::default()
        };
        let mut session = LiveSession::start(
            move |output, reference| noise.fill(output, reference),
            &config,
            &DeviceConfig::default(),
        )
        .unwrap();
        std::thread::sleep(Duration::from_secs(2));
        let snapshot = session.latest(2 * period);
        assert_eq!(snapshot.inputs.num_time_steps(), 2 * period);
        assert!(snapshot.reference.channel(0).iter().any(|&s| s != 0.0));
        assert_eq!(session.dropped_frames(), 0);
        session.stop().unwrap();
    }

    #[test]
    fn invalid_live_config_fails_before_opening_a_device() {
        let config = LiveSessionConfig {
            inputs: vec![],
            ..Default::default()
        };
        let result = LiveSession::start(|_, _| {}, &config, &DeviceConfig::default());
        assert!(matches!(
            result,
            Err(PlaybackError::Record(RecordError::NoInputs))
        ));
    }

    #[test]
    fn sample_rate_must_be_whole() {
        assert_eq!(whole_sample_rate(48_000.0).unwrap(), 48_000);
        for rate in [44_100.5, 0.0, 0.5, f64::NAN, f64::INFINITY, 1e12] {
            assert!(matches!(
                whole_sample_rate(rate),
                Err(PlaybackError::FractionalSampleRate(_))
            ));
        }
    }

    #[test]
    fn stream_config_uses_the_device_settings() {
        let device = DeviceConfig {
            num_frames: 128,
            duplex_latency_ms: 40,
            ..Default::default()
        };
        let config = device.stream_config(44_100.0, 3, 2).unwrap();
        assert_eq!(config.num_input_channels, 3);
        assert_eq!(config.num_output_channels, 2);
        assert_eq!(config.sample_rate, 44_100);
        assert_eq!(config.num_frames, 128);
        assert_eq!(config.duplex_latency_ms, 40);
    }

    #[test]
    fn invalid_steps_fail_before_opening_a_device() {
        let result = play_and_record(vec![], &SequenceConfig::default(), &DeviceConfig::default());
        assert!(matches!(
            result,
            Err(PlaybackError::Record(RecordError::NoSteps))
        ));
    }
}
