//! Runs a sweep measurement in the background and turns the recordings into responses.

use std::f64::consts::TAU;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use audio_lab::dsp::{ConvolveMode, DeconvolutionConfig, convolve, deconvolve, window_and_trim};
use audio_lab::signal::measure::{SequenceConfig, Step};
use audio_lab::signal::ndarray::{Array2, Axis};
use audio_lab::signal::playback::{DeviceConfig, play_and_record_cancellable};
use audio_lab::signal::{FreqSignal, SweepConfig, SweepType, TimeSignal, generate_sweep};
use chrono::{DateTime, Local};
use num::complex::Complex64;

use serde::{Deserialize, Serialize};

use crate::average::Method;
use crate::live::LiveRequest;
use crate::room::{self, RoomAcoustics};

/// Silence before the first sweep.
const WARMUP: Duration = Duration::from_millis(300);
/// Channels of the simulated device.
pub const SIMULATED_CHANNELS: u16 = 4;

/// One output or input channel in the setup: whether it takes part and its name.
#[derive(Clone)]
pub struct Channel {
    pub enabled: bool,
    pub name: String,
}

/// What the phase of a sweep measurement counts from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimeZero {
    /// Each response's own peak: the delays between the speakers are lost.
    OwnPeak,
    /// At each mic, the peak of the speaker on this output, for all speakers.
    Speaker(u16),
}

/// Everything the setup panel lets you choose.
pub struct Settings {
    /// Measure live with noise instead of with sweeps.
    pub live: bool,
    /// Name of the next measurement.
    pub name: String,
    /// Measure a simulated room instead of a device, to try the app without hardware.
    pub simulated: bool,
    /// `None` for the system default.
    pub output_device: Option<String>,
    pub input_device: Option<String>,
    /// One per channel of the output device: the speakers.
    pub outputs: Vec<Channel>,
    /// One per channel of the input device: the microphones.
    pub inputs: Vec<Channel>,
    pub sample_rate: u32,
    /// The sweep is 2^n samples long.
    pub sweep_exponent: u32,
    /// Peak level of the sweep in dBFS.
    pub level_db: f64,
    pub freq_low: f64,
    pub freq_high: f64,
    /// Recorded after each sweep, for the reverb and the device latency.
    pub tail_ms: f64,
    /// How much of each impulse response is kept, after its start.
    pub ir_length_ms: f64,
    /// What the phase counts from, with sweeps.
    pub time_zero: TimeZero,
    /// Noise periods averaged per live update.
    pub periods: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            live: false,
            name: "Measurement 1".into(),
            simulated: false,
            output_device: None,
            input_device: None,
            outputs: Vec::new(),
            inputs: Vec::new(),
            sample_rate: 48_000,
            sweep_exponent: 16,
            level_db: -12.0,
            freq_low: 20.0,
            freq_high: 20_000.0,
            tail_ms: 1500.0,
            ir_length_ms: 500.0,
            time_zero: TimeZero::Speaker(0),
            periods: 4,
        }
    }
}

impl Settings {
    /// Matches the channel lists to the devices' channel counts, keeping names and choices.
    /// The first channel of an empty list starts enabled.
    pub fn sync_channels(&mut self, num_outputs: u16, num_inputs: u16) {
        resize(&mut self.outputs, num_outputs, "Speaker");
        resize(&mut self.inputs, num_inputs, "Mic");
    }

    pub fn sweep_len(&self) -> usize {
        1 << self.sweep_exponent
    }

    /// Why the measurement can't start, if it can't.
    pub fn problem(&self) -> Option<String> {
        if !self.outputs.iter().any(|c| c.enabled) {
            return Some("Choose at least one speaker.".into());
        }
        if !self.inputs.iter().any(|c| c.enabled) {
            return Some("Choose at least one microphone.".into());
        }
        // the curves and folders are named after them
        for (channels, kind) in [(&self.outputs, "speaker"), (&self.inputs, "microphone")] {
            if channels
                .iter()
                .any(|c| c.enabled && c.name.trim().is_empty())
            {
                return Some(format!("Give every {kind} a name."));
            }
            if let Some(name) = duplicate_name(channels) {
                return Some(format!("Two {kind}s are called “{name}”."));
            }
        }
        let nyquist = f64::from(self.sample_rate) / 2.0;
        if !self.live
            && !(self.freq_low > 0.0 && self.freq_low < self.freq_high && self.freq_high <= nyquist)
        {
            return Some(format!(
                "The frequency range must lie between 0 and {nyquist:.0} Hz."
            ));
        }
        None
    }

    /// `None` for the simulated device.
    fn device(&self) -> Option<DeviceConfig> {
        (!self.simulated).then(|| DeviceConfig {
            input_device: self.input_device.clone(),
            output_device: self.output_device.clone(),
            ..Default::default()
        })
    }

    /// The time zero chosen. A speaker that doesn't take part is replaced by the first that
    /// does.
    pub fn time_zero(&self) -> TimeZero {
        let TimeZero::Speaker(chosen) = self.time_zero else {
            return self.time_zero;
        };
        let speakers = enabled(&self.outputs);
        if speakers.iter().any(|(output, _)| *output == chosen) {
            return self.time_zero;
        }
        speakers
            .first()
            .map_or(TimeZero::OwnPeak, |(output, _)| TimeZero::Speaker(*output))
    }

    /// What to measure with sweeps, for the background thread.
    pub fn request(&self) -> Request {
        Request {
            device: self.device(),
            speakers: enabled(&self.outputs),
            mics: enabled(&self.inputs),
            sample_rate: f64::from(self.sample_rate),
            sweep_len: self.sweep_len(),
            level_db: self.level_db,
            range: self.freq_low..self.freq_high,
            tail: Duration::from_secs_f64(self.tail_ms / 1000.0),
            ir_length: self.ir_length_ms / 1000.0,
            time_zero: self.time_zero(),
        }
    }

    /// What to measure live.
    pub fn live_request(&self) -> LiveRequest {
        LiveRequest {
            device: self.device(),
            speakers: enabled(&self.outputs),
            mics: enabled(&self.inputs),
            sample_rate: f64::from(self.sample_rate),
            level_db: self.level_db,
            periods: self.periods,
        }
    }
}

/// Whether two names are the same to a reader: whatever the case and the spaces around them.
pub fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

/// A name that two of the channels taking part share, if there is one.
fn duplicate_name(channels: &[Channel]) -> Option<String> {
    let enabled: Vec<&Channel> = channels.iter().filter(|c| c.enabled).collect();
    enabled.iter().enumerate().find_map(|(index, channel)| {
        enabled[index + 1..]
            .iter()
            .any(|other| same_name(&channel.name, &other.name))
            .then(|| channel.name.trim().to_string())
    })
}

/// Whether the `index`th channel takes part and another one that does has its name.
pub fn is_duplicate(channels: &[Channel], index: usize) -> bool {
    let Some(channel) = channels.get(index).filter(|c| c.enabled) else {
        return false;
    };
    channels
        .iter()
        .enumerate()
        .any(|(other, c)| other != index && c.enabled && same_name(&c.name, &channel.name))
}

/// Whether to mark the `index`th channel as having a taken name. Of the channels taking part
/// that share a name, one is marked, so that the field being edited isn't lost among red
/// ones: the one `edited` last, or else those after the first.
pub fn is_marked(channels: &[Channel], index: usize, edited: Option<usize>) -> bool {
    if !is_duplicate(channels, index) {
        return false;
    }
    let name = &channels[index].name;
    let sharing: Vec<usize> = (0..channels.len())
        .filter(|&i| channels[i].enabled && same_name(&channels[i].name, name))
        .collect();
    match edited {
        Some(edited) if sharing.contains(&edited) => edited == index,
        _ => index != sharing[0],
    }
}

/// The channels that take part: their number and name.
fn enabled(channels: &[Channel]) -> Vec<(u16, String)> {
    channels
        .iter()
        .enumerate()
        .filter(|(_, channel)| channel.enabled)
        .map(|(index, channel)| (index as u16, channel.name.clone()))
        .collect()
}

fn resize(channels: &mut Vec<Channel>, len: u16, prefix: &str) {
    let was_empty = channels.is_empty();
    let len = usize::from(len);
    while channels.len() < len {
        channels.push(Channel {
            enabled: was_empty && channels.is_empty(),
            name: format!("{prefix} {}", channels.len() + 1),
        });
    }
    channels.truncate(len);
}

/// A measurement to run: one sweep per speaker, all mics recording.
#[derive(Clone)]
pub struct Request {
    /// `None` for the simulated device.
    device: Option<DeviceConfig>,
    /// Channel and name of each speaker.
    speakers: Vec<(u16, String)>,
    mics: Vec<(u16, String)>,
    sample_rate: f64,
    sweep_len: usize,
    level_db: f64,
    pub range: Range<f64>,
    tail: Duration,
    /// Seconds.
    ir_length: f64,
    time_zero: TimeZero,
}

impl Request {
    pub fn is_simulated(&self) -> bool {
        self.device.is_none()
    }

    /// About how long the measurement takes.
    pub fn duration(&self) -> Duration {
        let Some(device) = &self.device else {
            return Duration::ZERO;
        };
        let sweep = Duration::from_secs_f64(self.sweep_len as f64 / self.sample_rate);
        device.settle + WARMUP + (sweep + self.tail) * self.speakers.len() as u32
    }

    /// How it measures, a line each, for the info of the measurement.
    pub fn describe(&self) -> Vec<String> {
        vec![
            format!(
                "Sweep of {:.1} s, {:.0}–{:.0} Hz, {:.0} dBFS",
                self.sweep_len as f64 / self.sample_rate,
                self.range.start,
                self.range.end,
                self.level_db
            ),
            format!(
                "Tail {:.0} ms, IR window {:.0} ms",
                self.tail.as_secs_f64() * 1000.0,
                self.ir_length * 1000.0
            ),
            self.describe_time_zero(),
            describe_device(self.device.as_ref(), self.sample_rate),
        ]
    }

    /// The name of the speaker the phase counts from, if it does.
    fn reference(&self) -> Option<&str> {
        let TimeZero::Speaker(reference) = self.time_zero else {
            return None;
        };
        self.speakers
            .iter()
            .find(|(output, _)| *output == reference)
            .map(|(_, name)| name.as_str())
    }

    fn describe_time_zero(&self) -> String {
        match self.reference() {
            Some(speaker) => format!("Phase from the peak of {speaker}"),
            None => "Phase from each response's own peak".into(),
        }
    }
}

/// The devices and the sample rate, for the info of a measurement.
pub fn describe_device(device: Option<&DeviceConfig>, sample_rate: f64) -> String {
    let rate = format!("{:.0} Hz", sample_rate);
    let Some(device) = device else {
        return format!("Simulated device, {rate}");
    };
    let name = |name: &Option<String>| name.clone().unwrap_or_else(|| "system default".into());
    format!(
        "{} → {}, {rate}",
        name(&device.output_device),
        name(&device.input_device)
    )
}

/// Where a response comes from.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// Measured with sweeps or live noise.
    #[default]
    Measured,
    /// Read from an impulse response file.
    Imported,
    /// Averaged from other responses.
    Average(Method),
}

impl Origin {
    /// Whether it has a real phase and impulse response. Power and dB averages have a magnitude
    /// only: an average over positions has no phase of its own.
    pub fn has_phase(self) -> bool {
        !matches!(self, Origin::Average(Method::Power | Method::Decibel))
    }
}

/// The response from one speaker to one mic, from a sweep or live noise. With noise on several
/// speakers at once, `speaker` names all of them.
#[derive(Clone)]
pub struct Response {
    pub speaker: String,
    pub mic: String,
    pub origin: Origin,
    /// The impulse response from its start, windowed. For a response without a phase (see
    /// [`Origin::has_phase`]) a minimum phase stand-in that only stores the magnitude: it isn't
    /// shown, exported or vector averaged.
    pub impulse_response: TimeSignal,
    /// Where `impulse_response` starts in the recording, in samples. Includes the latency.
    pub start: usize,
    /// The frequency response, with the phase relative to the time zero chosen (see
    /// [`TimeZero`]), or for a live one to the delay found or given.
    pub frequency_response: FreqSignal,
    /// The delay taken out of the phase of `frequency_response`, in samples from the start of
    /// `impulse_response`: with it, the frequency response follows from the impulse response.
    /// Negative if the time zero lies before it.
    pub delay: f64,
    /// How far each frequency can be trusted, from 0 to 1 (in the real part), for a live
    /// measurement: where it is low, room noise or distortion dominate. `None` for a sweep.
    pub coherence: Option<FreqSignal>,
    /// Peak level of the recording in dBFS. `None` for an imported impulse response.
    pub peak_db: Option<f64>,
    /// The room acoustics, from the impulse response without its window. `None` for a live
    /// measurement: its impulse response is only as long as a noise period.
    pub room: Option<RoomAcoustics>,
}

/// The peak level in dBFS from which a recording counts as clipping.
pub const CLIPPING_LEVEL_DB: f64 = -0.1;

impl Response {
    /// Whether its recording clips. Never for a response without a recording of its own, like
    /// an average or an imported impulse response.
    pub fn clips(&self) -> bool {
        self.peak_db.is_some_and(|peak| peak >= CLIPPING_LEVEL_DB)
    }

    /// Where the peak is, in samples from the start of `impulse_response`. For a live
    /// measurement the delay found or given; for one without a phase its start.
    pub fn peak(&self) -> f64 {
        if self.coherence.is_some() || !self.origin.has_phase() {
            self.delay
        } else {
            peak_index(&self.impulse_response) as f64
        }
    }

    /// Takes `delay` samples out of the phase instead.
    fn set_delay(&mut self, delay: f64) {
        self.delay = delay;
        self.frequency_response = response_without_delay(&self.impulse_response, delay);
    }
}

pub struct Outcome {
    pub responses: Vec<Response>,
    /// Problems with single responses, e.g. clipping.
    pub warnings: Vec<String>,
}

/// A measurement that is running: what it measures and how far along it is. The work itself
/// runs as a background task of the app.
pub struct Job {
    started: Instant,
    /// Set to stop it: the device stops within a few tens of milliseconds.
    cancel: Arc<AtomicBool>,
    /// When it started, by the clock.
    pub started_at: DateTime<Local>,
    expected: Duration,
    pub request: Request,
}

impl Job {
    pub fn new(request: Request) -> Self {
        Self {
            started: Instant::now(),
            cancel: Arc::default(),
            started_at: Local::now(),
            expected: request.duration(),
            request,
        }
    }

    /// From 0 to 1, by the time it is expected to take. Stays below 1 until it is done.
    pub fn progress(&self) -> f32 {
        if self.expected.is_zero() {
            return 0.99;
        }
        (self.started.elapsed().as_secs_f32() / self.expected.as_secs_f32()).min(0.99)
    }

    /// Stops it: [`run`] returns early, and what it found is thrown away.
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_stopped(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// For [`run`], to tell it to stop.
    pub fn cancel(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    pub fn remaining(&self) -> Duration {
        self.expected.saturating_sub(self.started.elapsed())
    }
}

/// Plays the sweeps and records, or simulates that, and finds the responses. Blocks until done,
/// or until `cancel` is set.
pub fn run(request: &Request, cancel: &AtomicBool) -> Result<Outcome, String> {
    let stopped = || cancel.load(Ordering::Relaxed);
    let sample_rate = request.sample_rate;
    let sweep = generate_sweep(
        request.sweep_len,
        request.range.clone(),
        SweepConfig {
            amplitude: 10f64.powf(request.level_db / 20.0),
            sample_rate,
            num_channels: 1,
            // a full cycle of 20 Hz, so the sweep doesn't start with a click
            fade_in: (0.05 * sample_rate) as usize,
            fade_out: 90,
            sweep_type: SweepType::Exponential,
        },
    )
    .map_err(|error| error.to_string())?;

    let config = SequenceConfig {
        inputs: request.mics.iter().map(|(channel, _)| *channel).collect(),
        warmup: WARMUP,
        tail: request.tail,
    };
    let recordings = match &request.device {
        Some(device) => {
            // one step per speaker: they play one after another
            let steps = request
                .speakers
                .iter()
                .map(|(output, _)| Step::new(vec![*output], sweep.clone()))
                .collect();
            play_and_record_cancellable(steps, &config, device, cancel)
                .map_err(|error| error.to_string())?
        }
        None => simulate(&sweep, request, cancel)?,
    };

    let deconvolution = DeconvolutionConfig::default().with_frequency_range(request.range.clone());
    let filters = room::Filters::new(sample_rate);
    let mut outcome = Outcome {
        responses: Vec::new(),
        warnings: Vec::new(),
    };
    for ((_, speaker), recording) in request.speakers.iter().zip(&recordings) {
        for (index, (_, mic)) in request.mics.iter().enumerate() {
            if stopped() {
                return Err(STOPPED.into());
            }
            let label = format!("{speaker} → {mic}");
            let recorded = channel(recording, index);
            let peak = recorded
                .channel(0)
                .iter()
                .fold(1e-12f64, |m, s| m.max(s.abs()));
            if peak >= 1.0 {
                outcome.warnings.push(format!(
                    "{label}: the recording clips, lower the level or the input gain"
                ));
            }
            let ir = deconvolve(&recorded, &sweep, &deconvolution).map_err(|e| e.to_string())?;
            let (impulse_response, starts) = match window_and_trim(&ir, request.ir_length) {
                Ok(trimmed) => trimmed,
                Err(error) => {
                    outcome
                        .warnings
                        .push(format!("{label}: no impulse response found ({error})"));
                    continue;
                }
            };
            // the reverb and its noise, before the window cuts them off
            let tail_len = recorded.num_time_steps().saturating_sub(request.sweep_len);
            let room = filters
                .as_ref()
                .map(|filters| room::analyze(&room::decay_part(&ir, starts[0], tail_len), filters));
            let delay = peak_index(&impulse_response) as f64;
            outcome.responses.push(Response {
                speaker: speaker.clone(),
                mic: mic.clone(),
                origin: Origin::Measured,
                frequency_response: response_without_delay(&impulse_response, delay),
                delay,
                coherence: None,
                impulse_response,
                start: starts[0],
                peak_db: Some(20.0 * peak.log10()),
                room,
            });
        }
    }
    if outcome.responses.is_empty() {
        let mut message = "No impulse response found, check the routing and levels.".to_string();
        for warning in &outcome.warnings {
            message.push('\n');
            message.push_str(warning);
        }
        return Err(message);
    }
    if let Some(reference) = request.reference() {
        count_from_speaker(&mut outcome, reference);
    }
    Ok(outcome)
}

/// Makes the phases at each mic count from the peak of the speaker `reference`, so the delays
/// between the speakers show in them. All sweeps of a run share one stream, so their starts
/// are comparable. Warns where the speaker has no response.
fn count_from_speaker(outcome: &mut Outcome, reference: &str) {
    let zeros: Vec<(String, f64)> = outcome
        .responses
        .iter()
        .filter(|r| r.speaker == reference)
        .map(|r| (r.mic.clone(), r.start as f64 + r.peak()))
        .collect();
    let mut without: Vec<String> = Vec::new();
    for response in &mut outcome.responses {
        match zeros.iter().find(|(mic, _)| *mic == response.mic) {
            Some((_, zero)) => response.set_delay(zero - response.start as f64),
            None if !without.contains(&response.mic) => without.push(response.mic.clone()),
            None => {}
        }
    }
    for mic in without {
        outcome.warnings.push(format!(
            "{mic}: no response of {reference}, so each phase counts from its own peak"
        ));
    }
}

/// The frequency response of `ir`, with a delay of `delay` samples taken out of the phase,
/// usually up to the impulse response's peak: that delay would turn the phase so quickly that
/// it wraps every few Hz.
pub fn response_without_delay(ir: &TimeSignal, delay: f64) -> FreqSignal {
    let mut response = ir.to_freq();
    let freqs = response.freq_bins().to_owned();
    let sample_rate = ir.sample_rate();
    for (h, f) in response.channel_mut(0).iter_mut().zip(freqs) {
        *h *= Complex64::from_polar(1.0, TAU * f * delay / sample_rate);
    }
    response
}

/// The responses in an impulse response read from a file, one per channel, treated like a
/// measured one: from its start, windowed to `ir_length` seconds, with the room acoustics of
/// all of it. Each is named after `name`, with the channel if there are several. Channels
/// without an impulse response in them are left out, with a warning.
pub fn import(ir: &TimeSignal, name: &str, ir_length: f64) -> Outcome {
    let filters = room::Filters::new(ir.sample_rate());
    let mut outcome = Outcome {
        responses: Vec::new(),
        warnings: Vec::new(),
    };
    let num_channels = ir.num_channels();
    for index in 0..num_channels {
        let label = if num_channels == 1 {
            String::new()
        } else {
            format!("Channel {}", index + 1)
        };
        let single = channel(ir, index);
        let (impulse_response, starts) = match window_and_trim(&single, ir_length) {
            Ok(trimmed) => trimmed,
            Err(error) => {
                let which = if label.is_empty() { name } else { &label };
                outcome
                    .warnings
                    .push(format!("{which}: no impulse response found ({error})"));
                continue;
            }
        };
        let start = starts[0];
        let room = filters.as_ref().map(|filters| {
            let len = single.num_time_steps().saturating_sub(start);
            room::analyze(&room::decay_part(&single, start, len), filters)
        });
        let delay = peak_index(&impulse_response) as f64;
        outcome.responses.push(Response {
            speaker: name.to_string(),
            mic: label,
            origin: Origin::Imported,
            frequency_response: response_without_delay(&impulse_response, delay),
            delay,
            coherence: None,
            impulse_response,
            start,
            peak_db: None,
            room,
        });
    }
    outcome
}

/// Index of the largest sample of the first channel.
pub fn peak_index(signal: &TimeSignal) -> usize {
    signal
        .channel(0)
        .iter()
        .enumerate()
        .fold(
            (0, 0.0),
            |best, (i, s)| {
                if s.abs() > best.1 { (i, s.abs()) } else { best }
            },
        )
        .0
}

/// One channel of `signal` as a mono signal.
fn channel(signal: &TimeSignal, index: usize) -> TimeSignal {
    let data = signal.channel(index).to_owned().insert_axis(Axis(0));
    TimeSignal::new(data, signal.sample_rate()).expect("valid sample rate")
}

/// Why [`run`] returned early.
const STOPPED: &str = "The measurement was stopped.";

/// Recordings like `play_and_record` returns them, from a made-up room: each speaker reaches
/// each mic with its own delay, a speaker-like band limit, a few reflections and reverb.
fn simulate(
    sweep: &TimeSignal,
    request: &Request,
    cancel: &AtomicBool,
) -> Result<Vec<TimeSignal>, String> {
    let sample_rate = request.sample_rate;
    let len = request.sweep_len + (request.tail.as_secs_f64() * sample_rate) as usize;
    let mut noise = Lcg(1);
    request
        .speakers
        .iter()
        .map(|&(speaker, _)| {
            let mut recording = Array2::zeros((request.mics.len(), len));
            for (index, &(mic, _)) in request.mics.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(STOPPED.to_string());
                }
                let ir = simulated_room(speaker, mic, sample_rate, &mut noise);
                let heard = convolve(sweep, &ir, ConvolveMode::Full).map_err(|e| e.to_string())?;
                for (dst, src) in recording
                    .row_mut(index)
                    .iter_mut()
                    .zip(heard.channel(0).iter())
                {
                    // and a little background noise
                    *dst = src + 1e-4 * noise.next();
                }
            }
            TimeSignal::new(recording, sample_rate).map_err(|error| error.to_string())
        })
        .collect()
}

/// A made-up impulse response from `speaker` to `mic`.
pub fn simulated_room(speaker: u16, mic: u16, sample_rate: f64, noise: &mut Lcg) -> TimeSignal {
    let samples = |ms: f64| (ms / 1000.0 * sample_rate) as usize;
    // long enough for the reverb to fall far below the noise, so its decay can be measured,
    // and short enough for the live simulation, which takes it as up to two noise periods
    let mut ir = vec![0.0; samples(650.0)];
    // device latency plus the distance, different for every pair
    let direct = samples(120.0 + 2.5 * f64::from(speaker) + 1.1 * f64::from(mic));
    ir[direct] = 0.5;
    for (delay_ms, gain) in [(1.9, -0.25), (4.7, 0.18), (9.3, -0.12), (17.0, 0.08)] {
        let at = direct + samples(delay_ms * (1.0 + 0.2 * f64::from(speaker)));
        ir[at] += gain;
    }
    // reverb: decaying noise, about 0.35 s to fall by 60 dB, with about as much energy as the
    // direct sound, like a few meters from the speaker in a living room
    let decay = (-6.9 / (0.35 * sample_rate)).exp();
    let mut envelope = 0.015;
    for sample in &mut ir[direct + samples(3.0)..] {
        *sample += envelope * noise.next();
        envelope *= decay;
    }
    // a speaker: high-pass around 60 Hz, low-pass around 12 kHz, a bit different per speaker
    let one_pole = |cutoff: f64| (-TAU * cutoff / sample_rate).exp();
    let (high_pass, low_pass) = (
        one_pole(60.0 + 30.0 * f64::from(speaker)),
        one_pole(12_000.0),
    );
    let (mut x_last, mut high, mut low) = (0.0, 0.0, 0.0);
    for sample in &mut ir {
        high = high_pass * (high + *sample - x_last);
        x_last = *sample;
        low = (1.0 - low_pass) * high + low_pass * low;
        *sample = low;
    }
    TimeSignal::new(
        Array2::from_shape_vec((1, ir.len()), ir).unwrap(),
        sample_rate,
    )
    .unwrap()
}

/// Repeatable noise between -1 and 1.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_response_clips_from_the_clipping_level() {
        let settings = {
            let mut settings = Settings {
                simulated: true,
                ..Default::default()
            };
            settings.sync_channels(SIMULATED_CHANNELS, SIMULATED_CHANNELS);
            settings
        };
        let outcome = run(&settings.request(), &AtomicBool::new(false)).unwrap();
        let mut response = outcome.responses[0].clone();
        assert!(!response.clips());
        for (peak_db, clips) in [
            (Some(0.0), true),
            (Some(CLIPPING_LEVEL_DB), true),
            (Some(CLIPPING_LEVEL_DB - 0.01), false),
            (None, false),
        ] {
            response.peak_db = peak_db;
            assert_eq!(response.clips(), clips, "{peak_db:?}");
        }
    }

    #[test]
    fn simulated_measurement_finds_every_response() {
        let mut settings = Settings {
            simulated: true,
            ..Default::default()
        };
        settings.sync_channels(SIMULATED_CHANNELS, SIMULATED_CHANNELS);
        settings.outputs[1].enabled = true;
        settings.inputs[2].enabled = true;
        let outcome = run(&settings.request(), &AtomicBool::new(false)).unwrap();
        assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);
        assert_eq!(outcome.responses.len(), 4);
        let names: Vec<_> = outcome
            .responses
            .iter()
            .map(|r| format!("{} → {}", r.speaker, r.mic))
            .collect();
        assert_eq!(
            names,
            [
                "Speaker 1 → Mic 1",
                "Speaker 1 → Mic 3",
                "Speaker 2 → Mic 1",
                "Speaker 2 → Mic 3"
            ]
        );
        // the latency of the simulated room
        let start_ms = outcome.responses[0].start as f64 / 48.0;
        assert!((115.0..121.0).contains(&start_ms), "{start_ms}");
        // and its reverb, about 0.35 s
        for response in &outcome.responses {
            let room = response.room.as_ref().unwrap();
            let t30 = room.broadband.as_ref().and_then(|p| p.t30).unwrap().seconds;
            assert!((0.3..0.4).contains(&t30), "{t30}");
        }
    }

    /// Two speakers and two mics of the simulated device, as `time_zero` tells.
    fn two_by_two(time_zero: TimeZero) -> Settings {
        let mut settings = Settings {
            simulated: true,
            time_zero,
            ..Default::default()
        };
        settings.sync_channels(SIMULATED_CHANNELS, SIMULATED_CHANNELS);
        settings.outputs[1].enabled = true;
        settings.inputs[2].enabled = true;
        settings
    }

    #[test]
    fn phases_count_from_the_reference_speaker() {
        let cancel = AtomicBool::new(false);
        let own = run(&two_by_two(TimeZero::OwnPeak).request(), &cancel).unwrap();
        let shared = run(&two_by_two(TimeZero::Speaker(1)).request(), &cancel).unwrap();
        for response in &own.responses {
            assert_eq!(response.delay, response.peak());
        }
        let zero = |r: &Response| r.start as f64 + r.delay;
        // each mic has one time zero, the peak of speaker 2
        for mic in ["Mic 1", "Mic 3"] {
            let at: Vec<&Response> = shared.responses.iter().filter(|r| r.mic == mic).collect();
            assert_eq!(at.len(), 2);
            assert_eq!(zero(at[0]), zero(at[1]));
            assert_eq!(at[1].speaker, "Speaker 2");
            assert_eq!(at[1].delay, at[1].peak());
            // speaker 1 is 2.5 ms closer: its phase leads by that
            let lead_ms = (at[0].delay - at[0].peak()) / 48.0;
            assert!((lead_ms - 2.5).abs() < 0.1, "{lead_ms}");
        }
        assert_ne!(zero(&shared.responses[0]), zero(&shared.responses[1]));

        // the phase between the speakers is that of the time between them
        let ratio = |outcome: &Outcome, hz: f64| {
            let h = |r: &Response| {
                let bins = r.frequency_response.freq_bins();
                let index = bins.iter().position(|&f| f >= hz).unwrap();
                (bins[index], r.frequency_response.channel(0)[index])
            };
            let (f, first) = h(&outcome.responses[0]);
            (f, h(&outcome.responses[2]).1 / first)
        };
        let late = (shared.responses[2].peak() + shared.responses[2].start as f64)
            - (shared.responses[0].peak() + shared.responses[0].start as f64);
        for hz in [80.0, 1000.0] {
            let (f, with_delay) = ratio(&shared, hz);
            let (_, without) = ratio(&own, hz);
            let expected = Complex64::from_polar(1.0, -TAU * f * late / 48_000.0);
            let error = (with_delay / without / expected).arg().to_degrees();
            assert!(error.abs() < 0.1, "{hz} Hz: {error}°");
        }
    }

    #[test]
    fn a_missing_reference_is_replaced() {
        // a speaker that doesn't take part
        let settings = two_by_two(TimeZero::Speaker(3));
        assert_eq!(settings.time_zero(), TimeZero::Speaker(0));

        // one without a response
        let request = two_by_two(TimeZero::OwnPeak).request();
        let mut outcome = run(&request, &AtomicBool::new(false)).unwrap();
        outcome
            .responses
            .retain(|r| (r.speaker.as_str(), r.mic.as_str()) != ("Speaker 1", "Mic 3"));
        count_from_speaker(&mut outcome, "Speaker 1");
        assert_eq!(
            outcome.warnings,
            ["Mic 3: no response of Speaker 1, so each phase counts from its own peak"]
        );
        let alone = &outcome.responses[2];
        assert_eq!((alone.mic.as_str(), alone.delay), ("Mic 3", alone.peak()));
    }

    #[test]
    fn speakers_and_mics_need_names_of_their_own() {
        let mut settings = Settings::default();
        settings.sync_channels(2, 2);
        for channel in settings.outputs.iter_mut().chain(&mut settings.inputs) {
            channel.enabled = true;
        }
        assert_eq!(settings.problem(), None);

        settings.outputs[1].name = " speaker 1 ".into();
        assert_eq!(
            settings.problem().as_deref(),
            Some("Two speakers are called “Speaker 1”.")
        );
        assert!(is_duplicate(&settings.outputs, 0) && is_duplicate(&settings.outputs, 1));
        // a speaker that doesn't take part may share its name
        settings.outputs[1].enabled = false;
        assert_eq!(settings.problem(), None);
        assert!(!is_duplicate(&settings.outputs, 0));

        // of those sharing a name, the one edited is marked, else the later ones
        settings.outputs[1].enabled = true;
        assert!(is_marked(&settings.outputs, 0, Some(0)));
        assert!(!is_marked(&settings.outputs, 1, Some(0)));
        assert!(!is_marked(&settings.outputs, 0, None));
        assert!(is_marked(&settings.outputs, 1, None));
        settings.outputs[1].enabled = false;

        settings.inputs[0].name = "  ".into();
        assert_eq!(
            settings.problem().as_deref(),
            Some("Give every microphone a name.")
        );
    }

    #[test]
    fn a_stopped_measurement_finds_nothing() {
        let mut settings = Settings {
            simulated: true,
            ..Default::default()
        };
        settings.sync_channels(SIMULATED_CHANNELS, SIMULATED_CHANNELS);
        let job = Job::new(settings.request());
        job.stop();
        assert!(job.is_stopped());
        assert_eq!(
            run(&job.request, &job.cancel()).err().as_deref(),
            Some(STOPPED)
        );
    }

    #[test]
    fn channel_lists_follow_the_device_and_keep_names() {
        let mut settings = Settings::default();
        settings.sync_channels(2, 1);
        assert!(settings.outputs[0].enabled && !settings.outputs[1].enabled);
        settings.outputs[1].name = "Sub".into();
        settings.sync_channels(4, 1);
        assert_eq!(settings.outputs[1].name, "Sub");
        assert_eq!(settings.outputs[3].name, "Speaker 4");
        assert!(!settings.outputs[3].enabled);
        settings.sync_channels(1, 1);
        assert_eq!(settings.outputs.len(), 1);
    }
}
