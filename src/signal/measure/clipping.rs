use crate::signal::TimeSignal;
use crate::signal::math::db_to_gain;

/// The peak level in dBFS from which a recording counts as clipping.
///
/// It is just below full scale: the highest positive sample of an integer converter is less
/// than 1.0, and converters and their analog stages can clip slightly below full scale.
pub const CLIPPING_LEVEL_DB: f64 = -0.1;

/// Whether each channel of a recording clips: its peak reaches [`CLIPPING_LEVEL_DB`] or more.
///
/// A clipped recording is distorted, so measure again at a lower level or input gain.
///
/// ```
/// use audio_lab::signal::measure::clipping_channels;
/// use audio_lab::signal::{SineConfig, generate_sine};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let config = SineConfig {
///     amplitude: 0.5,
///     ..Default::default()
/// };
/// let recording = generate_sine(48_000, 1_000.0, config)?;
/// assert_eq!(clipping_channels(&recording), [false]);
/// # Ok(())
/// # }
/// ```
pub fn clipping_channels(recording: &TimeSignal) -> Vec<bool> {
    let threshold = db_to_gain(CLIPPING_LEVEL_DB);
    recording
        .channel_iter()
        .map(|channel| channel.iter().any(|s| s.abs() >= threshold))
        .collect()
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn finds_the_clipping_channels() {
        let recording = TimeSignal::new(
            array![
                [0.0, 0.5, -0.9],
                // the highest positive sample of a 16 bit converter
                [0.0, f64::from(i16::MAX) / 32_768.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.5, 0.0],
            ],
            48_000.0,
        )
        .unwrap();
        assert_eq!(clipping_channels(&recording), [false, true, true, true]);
    }

    #[test]
    fn counts_from_the_clipping_level() {
        let at = |db: f64| TimeSignal::new(array![[db_to_gain(db)]], 48_000.0).unwrap();
        assert_eq!(clipping_channels(&at(CLIPPING_LEVEL_DB)), [true]);
        assert_eq!(clipping_channels(&at(CLIPPING_LEVEL_DB - 0.01)), [false]);
    }

    #[test]
    fn silence_does_not_clip() {
        let recording = TimeSignal::new(array![[0.0, 0.0], [0.0, 0.0]], 48_000.0).unwrap();
        assert_eq!(clipping_channels(&recording), [false, false]);
    }
}
