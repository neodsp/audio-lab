//! Checks before a measurement: plays a short test sound on one output at a time, to tell the
//! speakers apart, and meters the inputs.
//!
//! The test sound is what the measurement will play, at its level: noise of the same peak level
//! has much less power than a sweep, so it would let a sweep clip that looked fine.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, Instant};

use audio_lab::dsp::{ConvolveMode, convolve};
use audio_lab::signal::TimeSignal;
use audio_lab::signal::audio_blocks::AudioBlockMut;
use audio_lab::signal::measure::{NoiseSource, NoiseSourceConfig};
use audio_lab::signal::ndarray::Array2;
use audio_lab::signal::playback::{DeviceConfig, LiveSession, LiveSessionConfig};

use crate::live::{db_to_gain, period_len};
use crate::measure::{
    CLIPPING_LEVEL_DB, Lcg, Loopback, SIMULATED_LATENCY_MS, simulated_room, sweep,
};

/// How long the test sound is, in seconds.
const TEST_SECONDS: f64 = 1.0;
/// How long the test sound takes to fade when it is stopped, and the noise at its ends.
const FADE: Duration = Duration::from_millis(20);
/// How long a meter holds its peak.
const HOLD: Duration = Duration::from_secs(3);
/// Below this peak level, a mic is too quiet or not the right one.
const LOW_DB: f64 = -40.0;
/// Above this peak level, there is little headroom.
const HOT_DB: f64 = -6.0;
/// What a meter shows for silence.
pub const SILENCE_DB: f64 = -120.0;

/// The streams a check needs. It starts over when they change.
#[derive(Clone, PartialEq, Debug)]
pub struct CheckRequest {
    /// `None` for the simulated device.
    pub device: Option<DeviceConfig>,
    pub num_outputs: u16,
    /// The inputs to meter, at least one.
    pub inputs: Vec<u16>,
    pub loopback: Option<Loopback>,
    pub sample_rate: f64,
}

/// What to play: what the measurement will.
#[derive(Clone, PartialEq, Debug)]
pub enum TestSound {
    /// A sweep over a range in Hz.
    Sweep(Range<f64>),
    Noise,
}

impl TestSound {
    /// The samples at a peak level of 1, from and to silence.
    fn samples(&self, sample_rate: f64) -> Result<Vec<f32>, String> {
        let len = (TEST_SECONDS * sample_rate) as usize;
        match self {
            TestSound::Sweep(range) => {
                let sweep = sweep(len, range.clone(), 1.0, sample_rate)?;
                Ok(sweep.channel(0).iter().map(|&s| s as f32).collect())
            }
            TestSound::Noise => {
                let noise = NoiseSource::new(&NoiseSourceConfig {
                    period: period_len(sample_rate),
                    sample_rate,
                    ..Default::default()
                })
                .map_err(|error| error.to_string())?;
                let period = noise.period_signal();
                let period = period.channel(0);
                let fade = FADE.as_secs_f64() * sample_rate;
                Ok((0..len)
                    .map(|i| {
                        let edge = i.min(len - 1 - i) as f64 / fade;
                        (period[i % period.len()] * edge.min(1.0)) as f32
                    })
                    .collect())
            }
        }
    }
}

/// How good a peak level is for a measurement.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rating {
    Low,
    Good,
    Hot,
    Clipping,
}

impl Rating {
    pub fn of(peak_db: f64) -> Self {
        if peak_db >= CLIPPING_LEVEL_DB {
            Rating::Clipping
        } else if peak_db > HOT_DB {
            Rating::Hot
        } else if peak_db >= LOW_DB {
            Rating::Good
        } else {
            Rating::Low
        }
    }
}

/// The level of an input.
#[derive(Clone, Copy, Debug)]
pub struct Meter {
    pub input: u16,
    /// The peak level now, in dBFS.
    pub level_db: f64,
    /// The highest one lately.
    pub held_db: f64,
    held_at: Instant,
}

impl Meter {
    fn new(input: u16, now: Instant) -> Self {
        Self {
            input,
            level_db: SILENCE_DB,
            held_db: SILENCE_DB,
            held_at: now,
        }
    }

    fn update(&mut self, level_db: f64, now: Instant) {
        self.level_db = level_db;
        if level_db >= self.held_db || now.duration_since(self.held_at) > HOLD {
            self.held_db = level_db;
            self.held_at = now;
        }
    }
}

/// A running check.
pub struct Check {
    pub request: CheckRequest,
    pub meters: Vec<Meter>,
    source: Source,
    /// Linear gain of the test sound, as bits.
    gain: Arc<AtomicU32>,
    /// The number of the sound that plays, 0 for none.
    playing: Arc<AtomicU32>,
    /// The output it plays on.
    output: u16,
    /// The number given last.
    last: u32,
    polled: Instant,
}

enum Source {
    Device {
        session: Box<LiveSession>,
        commands: SyncSender<Command>,
        /// The sounds handed to the audio thread, kept so that it never frees one.
        sounds: Vec<Arc<[f32]>>,
    },
    Simulated(Simulation),
}

impl Check {
    /// Opens the device, without playing anything.
    pub fn start(request: CheckRequest, level_db: f64) -> Result<Self, String> {
        let gain = Arc::new(AtomicU32::new(db_to_gain(level_db).to_bits()));
        let playing = Arc::new(AtomicU32::new(0));
        let source = match &request.device {
            Some(device) => {
                let (commands, receiver) = sync_channel(8);
                let mut player = Player::new(
                    receiver,
                    Arc::clone(&gain),
                    Arc::clone(&playing),
                    (FADE.as_secs_f64() * request.sample_rate) as usize,
                );
                let config = LiveSessionConfig {
                    inputs: request.inputs.clone(),
                    num_output_channels: request.num_outputs,
                    sample_rate: request.sample_rate,
                    history: Duration::from_secs(2),
                };
                let session =
                    LiveSession::start(move |output, _| player.fill(output), &config, device)
                        .map_err(|error| error.to_string())?;
                Source::Device {
                    session: Box::new(session),
                    commands,
                    sounds: Vec::new(),
                }
            }
            None => Source::Simulated(Simulation {
                background: Lcg(1),
                heard: None,
            }),
        };
        let now = Instant::now();
        Ok(Self {
            meters: request
                .inputs
                .iter()
                .map(|&input| Meter::new(input, now))
                .collect(),
            request,
            source,
            gain,
            playing,
            output: 0,
            last: 0,
            polled: now,
        })
    }

    pub fn set_level(&self, level_db: f64) {
        self.gain
            .store(db_to_gain(level_db).to_bits(), Ordering::Relaxed);
    }

    /// The output the test sound plays on, if it does.
    pub fn playing(&self) -> Option<u16> {
        (self.playing.load(Ordering::Relaxed) != 0).then_some(self.output)
    }

    /// Plays `sound` on `output` and the loopback, instead of what plays now.
    pub fn play(&mut self, output: u16, sound: &TestSound) -> Result<(), String> {
        let samples: Arc<[f32]> = sound.samples(self.request.sample_rate)?.into();
        self.last = self.last.wrapping_add(1).max(1);
        match &mut self.source {
            Source::Device {
                commands, sounds, ..
            } => {
                // those only kept here are done
                sounds.retain(|sound| Arc::strong_count(sound) > 1);
                sounds.push(Arc::clone(&samples));
                let loopback = self.request.loopback.map(|l| l.output);
                commands
                    .try_send(Command::Play(Sound {
                        number: self.last,
                        samples,
                        output,
                        loopback: loopback.filter(|&l| l != output),
                        position: 0,
                    }))
                    .map_err(|_| "The audio device doesn't respond.".to_string())?;
            }
            Source::Simulated(simulation) => simulation.play(&self.request, output, &samples)?,
        }
        self.output = output;
        self.playing.store(self.last, Ordering::Relaxed);
        Ok(())
    }

    pub fn stop_playing(&mut self) {
        match &mut self.source {
            // a full queue means the device is stuck: nothing plays
            Source::Device { commands, .. } => drop(commands.try_send(Command::Stop)),
            Source::Simulated(simulation) => simulation.heard = None,
        }
        self.playing.store(0, Ordering::Relaxed);
    }

    /// Updates the meters. Call it regularly. Fails if the device stopped.
    pub fn poll(&mut self) -> Result<(), String> {
        let now = Instant::now();
        // a bit more than since the last time, so no peak is missed
        let seconds = now.duration_since(self.polled).as_secs_f64() * 1.5 + 0.02;
        let frames = (seconds * self.request.sample_rate) as usize;
        self.polled = now;
        let inputs = match &mut self.source {
            Source::Device { session, .. } => {
                if let Some(error) = session.status().error {
                    return Err(error.to_string());
                }
                session.latest(frames).inputs
            }
            Source::Simulated(simulation) => {
                let gain = f64::from(f32::from_bits(self.gain.load(Ordering::Relaxed)));
                if simulation.is_over(now) {
                    self.playing.store(0, Ordering::Relaxed);
                }
                simulation.latest(&self.request, frames, gain, now)
            }
        };
        for (meter, samples) in self.meters.iter_mut().zip(inputs.channel_iter()) {
            let peak = samples.iter().fold(0.0f64, |m, s| m.max(s.abs()));
            meter.update((20.0 * peak.log10()).max(SILENCE_DB), now);
        }
        Ok(())
    }
}

enum Command {
    Play(Sound),
    Stop,
}

/// A test sound and how far it has played.
struct Sound {
    number: u32,
    samples: Arc<[f32]>,
    output: u16,
    loopback: Option<u16>,
    position: usize,
}

/// Plays the test sounds on the audio thread. Real-time safe.
struct Player {
    commands: Receiver<Command>,
    gain: Arc<AtomicU32>,
    /// The gain at the end of the last block.
    current_gain: f32,
    playing: Arc<AtomicU32>,
    current: Option<Sound>,
    /// What to change to once the current sound has faded out, `None` to stay.
    next: Option<Option<Sound>>,
    /// Fades the current sound out, from 1 to 0.
    fade: f32,
    step: f32,
}

impl Player {
    fn new(
        commands: Receiver<Command>,
        gain: Arc<AtomicU32>,
        playing: Arc<AtomicU32>,
        fade_frames: usize,
    ) -> Self {
        Self {
            commands,
            current_gain: f32::from_bits(gain.load(Ordering::Relaxed)),
            gain,
            playing,
            current: None,
            next: None,
            fade: 1.0,
            step: 1.0 / fade_frames.max(1) as f32,
        }
    }

    fn fill(&mut self, output: &mut impl AudioBlockMut<f32>) {
        for channel in 0..output.num_channels() {
            output.channel_iter_mut(channel).for_each(|s| *s = 0.0);
        }
        while let Ok(command) = self.commands.try_recv() {
            self.next = Some(match command {
                Command::Play(sound) => Some(sound),
                Command::Stop => None,
            });
        }
        let num_frames = output.num_frames();
        let target = f32::from_bits(self.gain.load(Ordering::Relaxed));
        let start = self.current_gain;
        for frame in 0..num_frames {
            let gain = start + (target - start) * (frame + 1) as f32 / num_frames as f32;
            if self.next.is_some() {
                self.fade -= self.step;
                if self.fade <= 0.0 || self.current.is_none() {
                    self.current = self.next.take().flatten();
                    self.fade = 1.0;
                }
            }
            let Some(sound) = &mut self.current else {
                continue;
            };
            let Some(&sample) = sound.samples.get(sound.position) else {
                // unless another one was asked for meanwhile
                let _ = self.playing.compare_exchange(
                    sound.number,
                    0,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                self.current = None;
                continue;
            };
            sound.position += 1;
            for channel in [Some(sound.output), sound.loopback].into_iter().flatten() {
                if channel < output.num_channels() {
                    *output.sample_mut(channel, frame) = sample * gain * self.fade;
                }
            }
        }
        if num_frames > 0 {
            self.current_gain = target;
        }
    }
}

/// The room the simulated measurements measure.
struct Simulation {
    background: Lcg,
    heard: Option<Heard>,
}

/// What each input hears of a test sound at a peak level of 1.
struct Heard {
    since: Instant,
    inputs: Vec<Vec<f64>>,
}

impl Simulation {
    fn play(&mut self, request: &CheckRequest, output: u16, samples: &[f32]) -> Result<(), String> {
        let rate = request.sample_rate;
        let sound = TimeSignal::new(
            Array2::from_shape_fn((1, samples.len()), |(_, i)| f64::from(samples[i])),
            rate,
        )
        .map_err(|error| error.to_string())?;
        let mut noise = Lcg(1);
        let inputs = request
            .inputs
            .iter()
            .map(|&input| {
                if request.loopback.is_some_and(|l| l.input == input) {
                    let latency = (SIMULATED_LATENCY_MS / 1000.0 * rate) as usize;
                    let mut looped = vec![0.0; latency];
                    looped.extend(sound.channel(0).iter().map(|s| 0.9 * s));
                    return Ok(looped);
                }
                // nothing is heard of the cable
                if request.loopback.is_some_and(|l| l.output == output) {
                    return Ok(Vec::new());
                }
                let ir = simulated_room(output, input, rate, &mut noise);
                let heard = convolve(&sound, &ir, ConvolveMode::Full).map_err(|e| e.to_string())?;
                Ok(heard.channel(0).to_vec())
            })
            .collect::<Result<_, String>>()?;
        self.heard = Some(Heard {
            since: Instant::now(),
            inputs,
        });
        Ok(())
    }

    /// Whether the test sound has ended. What the room makes of it may still be heard.
    fn is_over(&self, now: Instant) -> bool {
        self.heard
            .as_ref()
            .is_none_or(|heard| now.duration_since(heard.since).as_secs_f64() > TEST_SECONDS)
    }

    fn latest(
        &mut self,
        request: &CheckRequest,
        frames: usize,
        gain: f64,
        now: Instant,
    ) -> TimeSignal {
        let mut data = Array2::zeros((request.inputs.len(), frames));
        for (index, mut row) in data.rows_mut().into_iter().enumerate() {
            for (i, sample) in row.iter_mut().enumerate() {
                let sound = self.heard.as_ref().and_then(|heard| {
                    let elapsed = now.duration_since(heard.since).as_secs_f64();
                    let end = (elapsed * request.sample_rate) as usize;
                    let at = (end + i).checked_sub(frames)?;
                    heard.inputs[index].get(at)
                });
                *sample = gain * sound.unwrap_or(&0.0) + 1e-4 * self.background.next();
            }
        }
        TimeSignal::new(data, request.sample_rate).expect("valid sample rate")
    }
}

#[cfg(test)]
mod tests {
    use audio_lab::signal::audio_blocks::{AudioBlock, Interleaved};

    use super::*;

    fn player() -> (Player, SyncSender<Command>, Arc<AtomicU32>, Arc<AtomicU32>) {
        let (sender, receiver) = sync_channel(8);
        let gain = Arc::new(AtomicU32::new(0.5f32.to_bits()));
        let playing = Arc::new(AtomicU32::new(0));
        let player = Player::new(receiver, Arc::clone(&gain), Arc::clone(&playing), 10);
        (player, sender, gain, playing)
    }

    fn sound(number: u32, output: u16, len: usize) -> Sound {
        Sound {
            number,
            samples: vec![1.0; len].into(),
            output,
            loopback: None,
            position: 0,
        }
    }

    /// The frames of `channel` of the next block of `len`.
    fn block(player: &mut Player, channel: u16, len: usize) -> Vec<f32> {
        let mut output = Interleaved::<f32>::new(3, len);
        player.fill(&mut output);
        (0..len).map(|i| output.sample(channel, i)).collect()
    }

    #[test]
    fn plays_on_one_output_and_the_loopback_at_the_level() {
        let (mut player, sender, _, playing) = player();
        playing.store(1, Ordering::Relaxed);
        let mut with_loopback = sound(1, 0, 100);
        with_loopback.loopback = Some(2);
        sender.try_send(Command::Play(with_loopback)).ok().unwrap();
        let mut output = Interleaved::<f32>::new(3, 50);
        player.fill(&mut output);
        for i in 0..50 {
            assert_eq!(output.sample(0, i), 0.5);
            assert_eq!(output.sample(1, i), 0.0);
            assert_eq!(output.sample(2, i), 0.5);
        }
        // it ends, and says so
        let rest = block(&mut player, 0, 100);
        assert!(rest[..50].iter().all(|&s| s == 0.5) && rest[50..].iter().all(|&s| s == 0.0));
        assert_eq!(playing.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stopping_and_changing_the_output_fade() {
        let (mut player, sender, _, playing) = player();
        sender
            .try_send(Command::Play(sound(1, 0, 1000)))
            .ok()
            .unwrap();
        block(&mut player, 0, 20);
        playing.store(2, Ordering::Relaxed);
        sender
            .try_send(Command::Play(sound(2, 1, 1000)))
            .ok()
            .unwrap();
        let mut output = Interleaved::<f32>::new(3, 40);
        player.fill(&mut output);
        let first: Vec<f32> = (0..40).map(|i| output.sample(0, i)).collect();
        assert!(first[0] < 0.5 && first[0] > 0.4, "{first:?}");
        assert!(first.windows(2).all(|w| w[1] <= w[0]));
        assert_eq!(first[20], 0.0);
        assert_eq!(output.sample(1, 0), 0.0, "never both at once");
        assert_eq!(output.sample(1, 20), 0.5);
        assert_eq!(playing.load(Ordering::Relaxed), 2);

        sender.try_send(Command::Stop).ok().unwrap();
        let stopped = block(&mut player, 1, 40);
        assert!(stopped[0] > 0.4 && stopped[20] == 0.0, "{stopped:?}");
    }

    #[test]
    fn a_new_level_ramps() {
        let (mut player, sender, gain, _) = player();
        sender
            .try_send(Command::Play(sound(1, 0, 1000)))
            .ok()
            .unwrap();
        block(&mut player, 0, 10);
        gain.store(0.1f32.to_bits(), Ordering::Relaxed);
        let ramp = block(&mut player, 0, 10);
        assert!(ramp.windows(2).all(|w| w[1] < w[0]), "{ramp:?}");
        assert!((ramp[9] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_sounds_are_at_full_scale_and_start_and_end_silent() {
        for sound in [TestSound::Sweep(20.0..20_000.0), TestSound::Noise] {
            let samples = sound.samples(48_000.0).unwrap();
            assert_eq!(samples.len(), 48_000);
            let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!((0.8..=1.001).contains(&peak), "{sound:?}: {peak}");
            for edge in [samples[0], samples[47_999]] {
                assert!(edge.abs() < 0.05, "{sound:?}: {edge}");
            }
        }
        assert!(TestSound::Sweep(20.0..30_000.0).samples(48_000.0).is_err());
    }

    #[test]
    fn levels_are_rated() {
        for (db, rating) in [
            (SILENCE_DB, Rating::Low),
            (-40.1, Rating::Low),
            (-40.0, Rating::Good),
            (-6.0, Rating::Good),
            (-5.9, Rating::Hot),
            (-0.2, Rating::Hot),
            (CLIPPING_LEVEL_DB, Rating::Clipping),
            (0.0, Rating::Clipping),
        ] {
            assert_eq!(Rating::of(db), rating, "{db}");
        }
    }

    #[test]
    fn a_meter_holds_its_peak_for_a_while() {
        let start = Instant::now();
        let mut meter = Meter::new(0, start);
        meter.update(-10.0, start);
        meter.update(-50.0, start + Duration::from_secs(1));
        assert_eq!((meter.level_db, meter.held_db), (-50.0, -10.0));
        meter.update(-50.0, start + Duration::from_secs(4));
        assert_eq!(meter.held_db, -50.0);
        // a higher one at once
        meter.update(-3.0, start + Duration::from_secs(5));
        assert_eq!(meter.held_db, -3.0);
    }

    #[test]
    fn the_simulated_device_is_heard_at_the_level() {
        let request = CheckRequest {
            device: None,
            num_outputs: 4,
            inputs: vec![0, 1, 3],
            loopback: Some(Loopback {
                output: 3,
                input: 3,
            }),
            sample_rate: 48_000.0,
        };
        let mut check = Check::start(request, -12.0).unwrap();
        check.poll().unwrap();
        assert!(
            check
                .meters
                .iter()
                .all(|m| Rating::of(m.held_db) == Rating::Low)
        );
        assert_eq!(check.playing(), None);

        check.play(1, &TestSound::Sweep(20.0..20_000.0)).unwrap();
        assert_eq!(check.playing(), Some(1));
        let ago = Duration::from_secs_f64(0.9);
        let heard = |check: &mut Check| {
            if let Source::Simulated(simulation) = &mut check.source {
                simulation.heard.as_mut().unwrap().since -= ago;
            }
            // as if it hadn't been polled since
            check.polled -= ago;
            check.poll().unwrap();
        };
        heard(&mut check);
        let levels: Vec<f64> = check.meters.iter().map(|m| m.held_db).collect();
        assert!(
            levels.iter().all(|&db| Rating::of(db) == Rating::Good),
            "{levels:?}"
        );
        // the cable: 0.9 of -12 dBFS
        assert!((levels[2] + 12.9).abs() < 0.3, "{levels:?}");
        // it ends
        heard(&mut check);
        assert_eq!(check.playing(), None);

        check.play(0, &TestSound::Noise).unwrap();
        check.stop_playing();
        assert_eq!(check.playing(), None);
    }
}
