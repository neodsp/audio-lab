//! Reverberation time, clarity and definition of a room, from a sweep recording.
//!
//! Deconvolves the recording of a sweep to an impulse response, prints the ISO 3382-1
//! parameters per octave band and overall, and plots the energy decay curve. The room is
//! simulated (decaying noise, with a reverberation time of 0.6 s, plus background noise), so
//! the example runs without audio hardware. To measure a real one, replace `simulate_recording`
//! with `play_and_record` as in `measure_impulse_response.rs`.
//!
//! ```sh
//! cargo run --release --example room_acoustics
//! ```

use audio_lab::dsp::{
    ConvolveMode, DeconvolutionConfig, RoomParameters, RoomParametersConfig, convolve, deconvolve,
    energy_decay_curve,
    filter_bank::{OctaveBands, OctaveBandsConfig},
    room_parameters, room_parameters_in_bands, trim_samples,
};
use audio_lab::plot::time::{TimePlotOptions, TimeValue, show_time_with_options};
use audio_lab::signal::{
    NoiseConfig, SweepConfig, TimeSignal, generate_noise, generate_sweep, mix_time,
};

const SAMPLE_RATE: f64 = 48_000.0;
const FREQUENCY_RANGE: std::ops::Range<f64> = 20.0..20_000.0;
const SWEEP_LEN: usize = 1 << 17;
/// Recorded after the sweep. Must be longer than the reverberation (plus the device latency),
/// so the impulse response ends in background noise.
const TAIL_LEN: usize = 72_000;
const REVERBERATION_TIME: f64 = 0.6;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sweep = generate_sweep(
        SWEEP_LEN,
        FREQUENCY_RANGE,
        SweepConfig {
            amplitude: 0.25,
            sample_rate: SAMPLE_RATE,
            ..Default::default()
        },
    )?;
    let recording = simulate_recording(&sweep)?;

    // Only the tail's length: the rest of the result isn't the room's response, and would be
    // taken for the noise floor. `window_and_trim` doesn't fit here, its fade shortens the decay.
    let deconvolution = DeconvolutionConfig::default()
        .with_frequency_range(FREQUENCY_RANGE)
        .with_response_len(TAIL_LEN);
    let ir = deconvolve(&recording, &sweep, &deconvolution)?;

    let config = RoomParametersConfig::default();
    let bands = OctaveBands::design(
        1,
        &OctaveBandsConfig {
            frequency_range: (125.0, 8_000.0),
            ..Default::default()
        },
        SAMPLE_RATE,
    )?;

    println!("    band  EDT (s)  T20 (s)  T30 (s)  C50 (dB)  C80 (dB)   D50  range (dB)");
    for band in room_parameters_in_bands(&ir, &bands, &config)? {
        print_row(
            &format!("{:.0} Hz", band.center_frequency),
            &band.channels[0],
        );
    }
    let overall = &room_parameters(&ir, &config)?[0];
    print_row("overall", overall);

    // the curve counts from the first sample, so start it where the impulse response does
    let ir = trim_samples(&ir, overall.start, TAIL_LEN as i64)?;
    let decay = energy_decay_curve(&ir, &config.energy_decay)?;
    // the plot converts amplitudes to dB, the curve is an energy
    let mut curve = decay.curve;
    curve.iter_mut().for_each(|energy| *energy = energy.sqrt());
    curve.set_comment(Some("Energy decay"));
    show_time_with_options(
        "Energy decay curve",
        &[&curve],
        TimePlotOptions {
            value: TimeValue::AmplitudeDb,
        },
    )?;
    Ok(())
}

/// What a mic in the simulated room records while a speaker plays `sweep`.
fn simulate_recording(sweep: &TimeSignal) -> Result<TimeSignal, Box<dyn std::error::Error>> {
    let noise = |len, amplitude, seed| {
        generate_noise(
            len,
            NoiseConfig {
                amplitude,
                sample_rate: SAMPLE_RATE,
                seed: Some(seed),
                ..Default::default()
            },
        )
    };
    let mut room = noise(TAIL_LEN + 1, 0.05, 1)?;
    for (n, sample) in room.iter_mut().enumerate() {
        *sample *= 10f64.powf(-3.0 * n as f64 / SAMPLE_RATE / REVERBERATION_TIME);
    }

    let len = SWEEP_LEN + TAIL_LEN;
    let recording = convolve(sweep, &room, ConvolveMode::Full)?;
    let background = noise(len, 0.001, 2)?;
    Ok(mix_time!(recording, background)?)
}

fn print_row(label: &str, parameters: &RoomParameters) {
    let time = |time: Option<audio_lab::dsp::DecayTime>| {
        time.map_or("-".into(), |time| format!("{:.2}", time.seconds))
    };
    println!(
        "{label:>8}  {:>7}  {:>7}  {:>7}  {:>8.1}  {:>8.1}  {:>4.2}  {:>10.0}",
        time(parameters.edt),
        time(parameters.t20),
        time(parameters.t30),
        parameters.c50,
        parameters.c80,
        parameters.d50,
        parameters.dynamic_range_db,
    );
}
