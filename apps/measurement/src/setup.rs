//! The setup of a new measurement, in the side bar: sweep or live, devices, speakers and
//! microphones, the sweep or the noise. Plays test sounds and meters the inputs before it starts.

use std::time::Duration;

use audio_lab::signal::playback::DeviceConfig;
use gpui_kit::base::FocusableExt as _;
use gpui_kit::base::Selectable as _;
use gpui_kit::component::button::{Button, ButtonGroup, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{Select, SelectEvent, SelectItem, SelectState};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{
    Disableable as _, IconName, IndexPath, Sizable as _, StyledExt as _, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::app::info_card;
use crate::check::{Cable, Check, CheckRequest, Meter, Rating};
use crate::devices::{self, DeviceList};
use crate::live::{LiveRequest, period_len};
use crate::measure::{self, Channel, Loopback, Request, Settings, TimeZero, is_marked, same_name};
use crate::theme::palette;

/// How often the meters of a check update.
const METER_UPDATE: Duration = Duration::from_millis(50);
/// Width of the labels in front of the controls.
const LABEL_WIDTH: f32 = 104.0;

/// An entry of a drop-down: what it shows and what it stands for.
#[derive(Clone)]
pub struct Choice<T> {
    title: SharedString,
    value: T,
}

impl<T: Clone + PartialEq + 'static> SelectItem for Choice<T> {
    type Value = T;

    fn title(&self) -> SharedString {
        self.title.clone()
    }

    fn value(&self) -> &T {
        &self.value
    }
}

type ChoiceState<T> = Entity<SelectState<Vec<Choice<T>>>>;

pub enum SetupEvent {
    Start(Request),
    StartLive(LiveRequest),
    /// Start a check, with what to do first.
    Check(FirstCheck),
    Close,
}

/// What a check does once it has started.
#[derive(Clone, Copy)]
pub enum FirstCheck {
    /// Only meter the inputs.
    Levels,
    /// Play the test sound on an output.
    Play(u16),
    /// Test the cable of the loopback.
    Cable,
}

/// A speaker or microphone in the setup: its name field.
struct ChannelRow {
    name: Entity<InputState>,
    _subscription: Subscription,
}

pub struct Setup {
    settings: Settings,
    devices: DeviceList,
    /// Why the last measurement failed.
    error: Option<String>,
    name: Entity<InputState>,
    /// What the user writes about the next measurement while setting it up. It goes with
    /// the measurement.
    notes: Entity<TextareaState>,
    /// The speaker and the microphone whose name or check box was changed last: of two
    /// with the same name, that one is marked.
    edited: [Option<usize>; 2],
    /// The names of the folders there are: a new one needs another.
    taken: Vec<String>,
    /// The name last filled in for the user, to tell whether they typed their own since.
    suggested_name: String,
    output_device: ChoiceState<Option<String>>,
    input_device: ChoiceState<Option<String>>,
    outputs: Vec<ChannelRow>,
    inputs: Vec<ChannelRow>,
    sample_rate: ChoiceState<u32>,
    sweep_len: ChoiceState<u32>,
    /// Noise periods averaged per live update.
    averaging: ChoiceState<usize>,
    level: Entity<SliderState>,
    freq_low: Entity<InputState>,
    freq_high: Entity<InputState>,
    tail: Entity<InputState>,
    ir_length: Entity<InputState>,
    /// What the phase of the sweeps counts from.
    time_zero: ChoiceState<TimeZero>,
    loopback_output: ChoiceState<u16>,
    loopback_input: ChoiceState<u16>,
    /// Taken out of the phase after the loopback.
    travel: Entity<InputState>,
    _subscriptions: Vec<Subscription>,
    _scan: Option<Task<()>>,
    /// The check of the speakers and levels, while it runs.
    check: Option<Check>,
    _check_ticker: Option<Task<()>>,
    /// What the last cable test found, and for which device, loopback and sample rate.
    cable: Option<(CableKey, Cable)>,
}

/// What a cable test is valid for.
type CableKey = (Option<DeviceConfig>, Option<Loopback>, f64);

fn cable_key(request: &CheckRequest) -> CableKey {
    (
        request.device.clone(),
        request.loopback,
        request.sample_rate,
    )
}

impl EventEmitter<SetupEvent> for Setup {}

impl Setup {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = Settings::default();
        let mut subscriptions = Vec::new();

        let name = cx.new(|cx| InputState::new(window, cx).default_value(settings.name.clone()));
        subscriptions.push(cx.subscribe(&name, |this, input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                this.settings.name = input.read(cx).value().to_string();
                cx.notify();
            }
        }));

        let notes = cx.new(|cx| {
            TextareaState::new(window, cx).placeholder("What is measured,\nwhat changed…")
        });

        let device_select = |window: &mut Window, cx: &mut Context<Self>| {
            let items = vec![Choice {
                title: "System default".into(),
                value: None,
            }];
            cx.new(|cx| SelectState::new(items, Some(IndexPath::new(0)), window, cx))
        };
        let output_device = device_select(window, cx);
        let input_device = device_select(window, cx);
        subscriptions.push(cx.subscribe_in(
            &output_device,
            window,
            |this, _, event: &SelectEvent<_>, window, cx| {
                let SelectEvent::Confirm(Some(device)) = event else {
                    return;
                };
                this.settings.output_device = device.clone();
                this.sync_channels(window, cx);
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &input_device,
            window,
            |this, _, event: &SelectEvent<_>, window, cx| {
                let SelectEvent::Confirm(Some(device)) = event else {
                    return;
                };
                this.settings.input_device = device.clone();
                this.sync_channels(window, cx);
            },
        ));

        let rates: Vec<Choice<u32>> = [44_100, 48_000, 88_200, 96_000]
            .into_iter()
            .map(|rate| Choice {
                title: format!("{rate} Hz").into(),
                value: rate,
            })
            .collect();
        let rate_index = rates.iter().position(|c| c.value == settings.sample_rate);
        let sample_rate =
            cx.new(|cx| SelectState::new(rates, rate_index.map(IndexPath::new), window, cx));
        subscriptions.push(cx.subscribe_in(
            &sample_rate,
            window,
            |this, _, event: &SelectEvent<_>, window, cx| {
                let SelectEvent::Confirm(Some(rate)) = event else {
                    return;
                };
                this.settings.sample_rate = *rate;
                this.update_sweep_lengths(window, cx);
                this.update_averaging(window, cx);
                cx.notify();
            },
        ));

        let sweep_len =
            cx.new(|cx| SelectState::new(sweep_lengths(settings.sample_rate), None, window, cx));
        subscriptions.push(
            cx.subscribe(&sweep_len, |this, _, event: &SelectEvent<_>, cx| {
                let SelectEvent::Confirm(Some(exponent)) = event else {
                    return;
                };
                this.settings.sweep_exponent = *exponent;
                cx.notify();
            }),
        );

        let averaging = cx
            .new(|cx| SelectState::new(averaging_choices(settings.sample_rate), None, window, cx));
        subscriptions.push(
            cx.subscribe(&averaging, |this, _, event: &SelectEvent<_>, cx| {
                let SelectEvent::Confirm(Some(periods)) = event else {
                    return;
                };
                this.settings.periods = *periods;
                cx.notify();
            }),
        );

        let level = cx.new(|_| {
            SliderState::new()
                .min(-60.0)
                .max(0.0)
                .step(1.0)
                .default_value(settings.level_db as f32)
        });
        subscriptions.push(cx.subscribe(&level, |this, _, event: &SliderEvent, cx| {
            let (SliderEvent::Change(value) | SliderEvent::Release(value)) = event;
            this.settings.level_db = f64::from(value.start());
            cx.notify();
        }));

        let mut number = |value: f64,
                          set: fn(&mut Settings, f64),
                          window: &mut Window,
                          cx: &mut Context<Self>| {
            let input = cx.new(|cx| InputState::new(window, cx).default_value(format!("{value}")));
            subscriptions.push(
                cx.subscribe(&input, move |this, input, event: &InputEvent, cx| {
                    if matches!(event, InputEvent::Change)
                        && let Ok(value) = input.read(cx).value().trim().parse::<f64>()
                    {
                        set(&mut this.settings, value);
                        cx.notify();
                    }
                }),
            );
            input
        };
        let freq_low = number(settings.freq_low, |s, v| s.freq_low = v, window, cx);
        let freq_high = number(settings.freq_high, |s, v| s.freq_high = v, window, cx);
        let tail = number(
            settings.tail_ms,
            |s, v| s.tail_ms = v.clamp(200.0, 10_000.0),
            window,
            cx,
        );
        let ir_length = number(
            settings.ir_length_ms,
            |s, v| s.ir_length_ms = v.clamp(10.0, 5_000.0),
            window,
            cx,
        );

        let travel = number(
            settings.travel_ms,
            |s, v| s.travel_ms = v.clamp(0.0, 1_000.0),
            window,
            cx,
        );

        let mut loopback_select =
            |set: fn(&mut Loopback, u16), window: &mut Window, cx: &mut Context<Self>| {
                let select = cx.new(|cx| SelectState::new(Vec::new(), None, window, cx));
                subscriptions.push(cx.subscribe(
                    &select,
                    move |this, _, event: &SelectEvent<_>, cx| {
                        let SelectEvent::Confirm(Some(channel)) = event else {
                            return;
                        };
                        if let Some(loopback) = &mut this.settings.loopback {
                            set(loopback, *channel);
                        }
                        cx.notify();
                    },
                ));
                select
            };
        let loopback_output = loopback_select(|l, channel| l.output = channel, window, cx);
        let loopback_input = loopback_select(|l, channel| l.input = channel, window, cx);

        let time_zero = cx.new(|cx| SelectState::new(Vec::new(), None, window, cx));
        subscriptions.push(
            cx.subscribe(&time_zero, |this, _, event: &SelectEvent<_>, cx| {
                let SelectEvent::Confirm(Some(time_zero)) = event else {
                    return;
                };
                this.settings.time_zero = *time_zero;
                cx.notify();
            }),
        );

        let mut setup = Self {
            suggested_name: settings.name.clone(),
            taken: Vec::new(),
            edited: [None; 2],
            settings,
            devices: DeviceList::Scanning,
            error: None,
            name,
            notes,
            output_device,
            input_device,
            outputs: Vec::new(),
            inputs: Vec::new(),
            sample_rate,
            sweep_len,
            averaging,
            level,
            freq_low,
            freq_high,
            tail,
            ir_length,
            time_zero,
            loopback_output,
            loopback_input,
            travel,
            _subscriptions: subscriptions,
            _scan: None,
            check: None,
            _check_ticker: None,
            cable: None,
        };
        setup.update_sweep_lengths(window, cx);
        setup.update_averaging(window, cx);
        setup.scan(window, cx);
        setup
    }

    /// The name the next measurement gets.
    pub fn name(&self) -> String {
        self.settings.name.trim().to_string()
    }

    /// How much of each impulse response is kept, after its start, in seconds.
    pub fn ir_length(&self) -> f64 {
        self.settings.ir_length_ms / 1000.0
    }

    /// The notes for the measurement that just started or finished; the field is cleared for
    /// the next one.
    pub fn take_notes(&mut self, window: &mut Window, cx: &mut Context<Self>) -> String {
        let text = self.notes.read(cx).value().to_string();
        self.notes
            .update(cx, |notes, cx| notes.set_value("", window, cx));
        text
    }

    pub fn set_error(&mut self, error: Option<String>, cx: &mut Context<Self>) {
        self.error = error;
        cx.notify();
    }

    /// After a measurement: fills in the next free number for the next one. `taken` are the
    /// names of the measurements there are.
    pub fn count_up<'a>(
        &mut self,
        taken: impl IntoIterator<Item = &'a str>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.taken = taken.into_iter().map(str::to_string).collect();
        let name = next_name(&self.settings.name, self.taken.iter().map(String::as_str));
        self.suggest_name(name, window, cx);
    }

    /// After deleting measurements: their numbers are free again, so the suggested name may
    /// go back down, to 1 once all are gone. A name the user typed stays.
    pub fn renumber<'a>(
        &mut self,
        taken: impl IntoIterator<Item = &'a str>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.taken = taken.into_iter().map(str::to_string).collect();
        if self.settings.name != self.suggested_name {
            // a name the user typed stays, but may now be taken
            cx.notify();
            return;
        }
        let name = next_name(&self.settings.name, self.taken.iter().map(String::as_str));
        self.suggest_name(name, window, cx);
    }

    /// Whether a folder already has the name the next measurement would get. An empty name
    /// gets a free one.
    fn name_taken(&self) -> bool {
        !self.settings.live
            && self
                .taken
                .iter()
                .any(|taken| same_name(taken, &self.settings.name))
    }

    /// Why the measurement can't start, if it can't.
    fn problem(&self) -> Option<String> {
        if self.name_taken() {
            return Some(format!(
                "There is a folder called “{}” already.",
                self.settings.name.trim()
            ));
        }
        self.settings.problem()
    }

    fn suggest_name(&mut self, name: String, window: &mut Window, cx: &mut Context<Self>) {
        if name != self.settings.name {
            self.name
                .update(cx, |input, cx| input.set_value(name.clone(), window, cx));
        }
        self.suggested_name = name.clone();
        self.settings.name = name;
        cx.notify();
    }

    /// Starts listing the devices in the background.
    fn scan(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.stop_check(cx);
        self.devices = DeviceList::Scanning;
        cx.notify();
        self._scan = Some(cx.spawn_in(window, async move |this, cx| {
            let result = cx.background_spawn(async { devices::list() }).await;
            this.update_in(cx, |this, window, cx| {
                this.devices = match result {
                    Ok(devices) => DeviceList::Ready(devices),
                    Err(error) => DeviceList::Failed(error),
                };
                this.update_device_choices(window, cx);
            })
            .ok();
        }));
    }

    fn update_device_choices(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let devices = self.devices.devices().cloned().unwrap_or_default();
        let choices = |list: &[devices::Device], default: &str| {
            let mut choices = vec![Choice {
                title: if default.is_empty() {
                    "System default".into()
                } else {
                    format!("System default ({default})").into()
                },
                value: None,
            }];
            choices.extend(list.iter().map(|device| Choice {
                title: match device.num_channels {
                    Some(n) => format!("{} ({n} ch)", device.name).into(),
                    None => device.name.clone().into(),
                },
                value: Some(device.name.clone()),
            }));
            choices
        };
        // a device that is gone falls back to the default
        let known = |chosen: &Option<String>, list: &[devices::Device]| {
            chosen
                .clone()
                .filter(|name| list.iter().any(|device| &device.name == name))
        };
        self.settings.output_device = known(&self.settings.output_device, &devices.outputs);
        self.settings.input_device = known(&self.settings.input_device, &devices.inputs);
        let output = self.settings.output_device.clone();
        let input = self.settings.input_device.clone();
        self.output_device.update(cx, |select, cx| {
            select.set_items(
                choices(&devices.outputs, &devices.default_output),
                window,
                cx,
            );
            select.set_selected_value(&output, window, cx);
        });
        self.input_device.update(cx, |select, cx| {
            select.set_items(choices(&devices.inputs, &devices.default_input), window, cx);
            select.set_selected_value(&input, window, cx);
        });
        self.sync_channels(window, cx);
    }

    fn update_sweep_lengths(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let exponent = self.settings.sweep_exponent;
        let lengths = sweep_lengths(self.settings.sample_rate);
        self.sweep_len.update(cx, |select, cx| {
            select.set_items(lengths, window, cx);
            select.set_selected_value(&exponent, window, cx);
        });
    }

    fn update_averaging(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let periods = self.settings.periods;
        let choices = averaging_choices(self.settings.sample_rate);
        self.averaging.update(cx, |select, cx| {
            select.set_items(choices, window, cx);
            select.set_selected_value(&periods, window, cx);
        });
    }

    /// Offers the channels for the loopback, and the speakers that take part and the loopback
    /// as time zero.
    fn update_time_zero(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = self.settings.time_zero();
        let choices = time_zero_choices(&self.settings.outputs, self.settings.loopback.is_some());
        self.time_zero.update(cx, |select, cx| {
            select.set_items(choices, window, cx);
            select.set_selected_value(&chosen, window, cx);
        });
        let Some(loopback) = self.settings.loopback else {
            return;
        };
        for (select, way, channels, chosen) in [
            (
                &self.loopback_output,
                "Output",
                &self.settings.outputs,
                loopback.output,
            ),
            (
                &self.loopback_input,
                "Input",
                &self.settings.inputs,
                loopback.input,
            ),
        ] {
            let choices: Vec<Choice<u16>> = (0..channels.len() as u16)
                .map(|channel| Choice {
                    title: format!("{way} {}", channel + 1).into(),
                    value: channel,
                })
                .collect();
            select.update(cx, |select, cx| {
                select.set_items(choices, window, cx);
                select.set_selected_value(&chosen, window, cx);
            });
        }
    }

    /// Matches the speakers and microphones to the chosen devices.
    fn sync_channels(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (num_outputs, num_inputs) = if self.settings.simulated {
            (measure::SIMULATED_CHANNELS, measure::SIMULATED_CHANNELS)
        } else {
            let devices = self.devices.devices().cloned().unwrap_or_default();
            (
                devices.num_outputs(self.settings.output_device.as_deref()),
                devices.num_inputs(self.settings.input_device.as_deref()),
            )
        };
        self.settings.sync_channels(num_outputs, num_inputs);
        sync_rows(&mut self.outputs, &self.settings.outputs, true, window, cx);
        sync_rows(&mut self.inputs, &self.settings.inputs, false, window, cx);
        self.update_time_zero(window, cx);
        cx.notify();
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        if self.problem().is_none() {
            // the measurement needs the device
            self.stop_check(cx);
            self.error = None;
            cx.emit(if self.settings.live {
                SetupEvent::StartLive(self.settings.live_request())
            } else {
                SetupEvent::Start(self.settings.request())
            });
        }
    }

    /// Opens the device to meter the inputs, and does what to do `first`.
    pub fn start_check(&mut self, first: FirstCheck, cx: &mut Context<Self>) {
        self.error = None;
        match Check::start(self.settings.check_request(), self.settings.level_db) {
            Ok(check) => self.check = Some(check),
            Err(error) => {
                self.stop_check(cx);
                self.set_error(Some(error), cx);
                return;
            }
        }
        self._check_ticker = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(METER_UPDATE).await;
                if this.update(cx, |this, cx| this.check_tick(cx)).is_err() {
                    break;
                }
            }
        }));
        match first {
            FirstCheck::Levels => {}
            FirstCheck::Play(output) => self.play(output, cx),
            FirstCheck::Cable => self.test_cable(cx),
        }
        cx.notify();
    }

    /// Lets go of the device.
    pub fn stop_check(&mut self, cx: &mut Context<Self>) {
        if self.check.take().is_some() {
            cx.notify();
        }
        self._check_ticker = None;
    }

    fn check_tick(&mut self, cx: &mut Context<Self>) {
        let Some(check) = &mut self.check else { return };
        // another device, loopback or sample rate
        if check.request != self.settings.check_request() {
            // the old stream goes first
            self.check = None;
            self.start_check(FirstCheck::Levels, cx);
            return;
        }
        check.set_level(self.settings.level_db);
        if let Err(error) = check.poll() {
            self.stop_check(cx);
            self.set_error(Some(error), cx);
        } else if let Some(cable) = check.take_cable() {
            self.cable = Some((cable_key(&check.request), cable));
        }
        cx.notify();
    }

    /// Tests the cable of the loopback, or stops the test.
    fn test_cable(&mut self, cx: &mut Context<Self>) {
        let range = self.settings.cable_range();
        let Some(check) = &mut self.check else {
            cx.emit(SetupEvent::Check(FirstCheck::Cable));
            return;
        };
        if check.is_testing_cable() {
            check.stop_playing();
        } else {
            // the result of the last test doesn't count anymore
            self.cable = None;
            self.error = check.test_cable(range).err();
        }
        cx.notify();
    }

    /// The button that tests the cable of the loopback, and what it found.
    fn render_cable(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let testing = self.check.as_ref().is_some_and(Check::is_testing_cable);
        let key = cable_key(&self.settings.check_request());
        let found = self
            .cable
            .as_ref()
            .filter(|(tested, _)| *tested == key)
            .map(|(_, cable)| *cable);
        let (text, color): (SharedString, Hsla) = if testing {
            ("Testing…".into(), palette::text_muted(cx))
        } else {
            match found {
                None => ("Not tested".into(), palette::text_placeholder(cx)),
                Some(Cable::Ok { latency_ms }) => (
                    format!("Cable OK, latency {latency_ms:.1} ms").into(),
                    palette::success(cx),
                ),
                Some(Cable::NoSignal) => (
                    "No signal: check the cable and channels".into(),
                    palette::warning(cx),
                ),
                Some(Cable::Clipping) => {
                    ("Clipping: lower the input gain".into(), palette::error(cx))
                }
            }
        };
        h_flex()
            .gap_2()
            .child(
                Button::new("test-cable")
                    .outline()
                    .xsmall()
                    .flex_shrink_0()
                    .icon(if testing {
                        IconName::Square
                    } else {
                        IconName::Play
                    })
                    .label(if testing { "Stop" } else { "Test cable" })
                    // a sound on a speaker by mistake
                    .disabled(self.settings.loopback_problem().is_some())
                    .on_click(cx.listener(|this, _, _, cx| this.test_cable(cx))),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_xs()
                    .text_color(color)
                    .child(text),
            )
    }

    /// Plays the test sound on `output`, or stops it there.
    fn play(&mut self, output: u16, cx: &mut Context<Self>) {
        let sound = self.settings.test_sound();
        let Some(check) = &mut self.check else {
            cx.emit(SetupEvent::Check(FirstCheck::Play(output)));
            return;
        };
        if check.playing() == Some(output) {
            check.stop_playing();
        } else {
            let result = check.play(output, &sound);
            self.error = result.err();
        }
        cx.notify();
    }

    /// The meter of `input`, while a check runs.
    fn render_meter(&self, input: u16, cx: &App) -> Option<Div> {
        let check = self.check.as_ref()?;
        let meter = check.meters.iter().find(|m| m.input == input)?;
        Some(level_meter(meter, self.settings.live, cx))
    }

    /// The button that starts and stops the check, and what the levels mean.
    fn render_check_button(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let checking = self.check.is_some();
        h_flex()
            .gap_1()
            .child(
                Button::new("check-levels")
                    .ghost()
                    .xsmall()
                    .label(if checking {
                        "Stop check"
                    } else {
                        "Check levels"
                    })
                    .selected(checking)
                    .on_click(cx.listener(|this, _, _, cx| {
                        if this.check.is_some() {
                            this.stop_check(cx);
                        } else {
                            cx.emit(SetupEvent::Check(FirstCheck::Levels));
                        }
                    })),
            )
            .child(levels_info(self.settings.live, cx))
    }

    /// Sweep or live.
    fn render_mode(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let live = self.settings.live;
        ButtonGroup::new("mode")
            .small()
            .outline()
            .w_full()
            // apart from the fields: it switches what they are
            .mb_2()
            .child(
                Button::new("mode-sweep")
                    .flex_1()
                    .icon(gpui_kit::assets::IconName::AudioWaveform)
                    .label("Sweep")
                    .selected(!live),
            )
            .child(
                Button::new("mode-live")
                    .flex_1()
                    .icon(gpui_kit::assets::IconName::Radio)
                    .label("Live")
                    .selected(live),
            )
            .on_click(cx.listener(|this, clicked: &Vec<usize>, _, cx| {
                this.settings.live = clicked.contains(&1);
                cx.notify();
            }))
    }

    fn render_noise(&self, cx: &App) -> impl IntoElement {
        v_flex()
            .gap_2()
            .child(row(
                cx,
                "Sample rate",
                Select::new(&self.sample_rate).small(),
            ))
            .child(row(cx, "Level", self.render_level(cx)))
            .child(row(cx, "Averaging", Select::new(&self.averaging).small()))
            .child(hint(
                cx,
                "Pink noise plays on the speakers until you stop it; switch them on and off \
                 while it runs. More averaging is steadier, less follows changes faster.",
            ))
    }

    fn render_level(&self, cx: &App) -> impl IntoElement {
        let level = self.settings.level_db;
        h_flex()
            .gap_3()
            .child(div().flex_1().child(Slider::new(&self.level)))
            .child(
                div()
                    .w(px(64.0))
                    .text_sm()
                    .text_color(palette::text_muted(cx))
                    .child(format!("{level:.0} dBFS")),
            )
    }

    fn render_devices(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut body = v_flex().gap_2().child(
            Checkbox::new("simulated")
                .small()
                .label("Simulated device (no hardware)")
                .checked(self.settings.simulated)
                .on_change(cx.listener(|this, checked: &bool, window, cx| {
                    this.settings.simulated = *checked;
                    this.sync_channels(window, cx);
                })),
        );
        if self.settings.simulated {
            return body;
        }
        body = match &self.devices {
            DeviceList::Scanning => body.child(
                h_flex()
                    .gap_2()
                    .text_sm()
                    .text_color(palette::text_muted(cx))
                    .child(Spinner::new().small())
                    .child("Looking for devices…"),
            ),
            DeviceList::Failed(error) => body
                .child(
                    div()
                        .text_sm()
                        .text_color(palette::error(cx))
                        .child(format!("No devices: {error}")),
                )
                .child(
                    Button::new("retry")
                        .small()
                        .label("Retry")
                        .on_click(cx.listener(|this, _, window, cx| this.scan(window, cx))),
                ),
            DeviceList::Ready(_) => body
                .child(row(
                    cx,
                    "Output",
                    Select::new(&self.output_device)
                        .small()
                        .menu_width(px(360.0)),
                ))
                .child(row(
                    cx,
                    "Input",
                    Select::new(&self.input_device)
                        .small()
                        .menu_width(px(360.0)),
                ))
                .child(
                    h_flex().child(
                        Button::new("refresh")
                            .ghost()
                            .xsmall()
                            .icon(IconName::RefreshCw)
                            .label("Refresh devices")
                            .on_click(cx.listener(|this, _, window, cx| this.scan(window, cx))),
                    ),
                ),
        };
        body
    }

    fn render_channels(&self, outputs: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let (rows, channels) = if outputs {
            (&self.outputs, &self.settings.outputs)
        } else {
            (&self.inputs, &self.settings.inputs)
        };
        let prefix = if outputs { "output" } else { "input" };
        let edited = self.edited[usize::from(!outputs)];
        let playing = self.check.as_ref().and_then(Check::playing);
        let loopback = self.settings.loopback.map(|l| l.output);
        v_flex()
            .gap_1()
            .children(
                rows.iter()
                    .zip(channels)
                    .enumerate()
                    .map(|(index, (row, channel))| {
                        h_flex()
                            .gap_2()
                            .child(
                                div().w(px(LABEL_WIDTH)).child(
                                    Checkbox::new(SharedString::from(format!("{prefix}-{index}")))
                                        .small()
                                        .label(format!("{}", index + 1))
                                        .checked(channel.enabled)
                                        .on_change(cx.listener(
                                            move |this, checked: &bool, window, cx| {
                                                let channels = if outputs {
                                                    &mut this.settings.outputs
                                                } else {
                                                    &mut this.settings.inputs
                                                };
                                                if let Some(channel) = channels.get_mut(index) {
                                                    channel.enabled = *checked;
                                                }
                                                this.edited[usize::from(!outputs)] = Some(index);
                                                this.update_time_zero(window, cx);
                                                cx.notify();
                                            },
                                        )),
                                ),
                            )
                            .child(
                                div().flex_1().child(
                                    Input::new(&row.name)
                                        .small()
                                        .disabled(!channel.enabled)
                                        .when(is_marked(channels, index, edited), |this| {
                                            this.focus_ring(false).border_color(palette::error(cx))
                                        }),
                                ),
                            )
                            .when(is_marked(channels, index, edited), |this| {
                                let kind = if outputs { "speaker" } else { "microphone" };
                                this.child(name_clash(
                                    SharedString::from(format!("{prefix}-clash-{index}")),
                                    format!("Another {kind} is called “{}”", channel.name.trim()),
                                    cx,
                                ))
                            })
                            // the loopback has a test of its own
                            .when(outputs && loopback != Some(index as u16), |this| {
                                let output = index as u16;
                                let playing = playing == Some(output);
                                this.child(
                                    Button::new(("play", index))
                                        .ghost()
                                        .xsmall()
                                        .icon(if playing {
                                            IconName::Square
                                        } else {
                                            IconName::Play
                                        })
                                        .tooltip(if playing {
                                            "Stop"
                                        } else {
                                            "Play a test sound here, at the level below"
                                        })
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.play(output, cx)
                                            }),
                                        ),
                                )
                            })
                            // also of those not chosen, to find the one a mic is connected to
                            .when(!outputs, |this| {
                                this.children(self.render_meter(index as u16, cx))
                            })
                    }),
            )
    }

    fn render_loopback(&self, cx: &mut Context<Self>) -> impl IntoElement {
        v_flex()
            .gap_2()
            .child(
                Checkbox::new("loopback")
                    .small()
                    .label("An output is wired back to an input")
                    .checked(self.settings.loopback.is_some())
                    .on_change(cx.listener(|this, checked: &bool, window, cx| {
                        this.settings.set_loopback(*checked);
                        this.update_time_zero(window, cx);
                        cx.notify();
                    })),
            )
            .when(self.settings.loopback.is_some(), |this| {
                this.child(row(
                    cx,
                    "Output",
                    Select::new(&self.loopback_output).small(),
                ))
                .child(row(cx, "Input", Select::new(&self.loopback_input).small()))
                .child(self.render_cable(cx))
                .child(hint(
                    cx,
                    "Connect no speaker to this output, switch phantom power off on this input, \
                     and start with a low gain.",
                ))
            })
    }

    fn render_sweep(&self, cx: &App) -> impl IntoElement {
        v_flex()
            .gap_2()
            .child(row(
                cx,
                "Sample rate",
                Select::new(&self.sample_rate).small(),
            ))
            .child(row(cx, "Length", Select::new(&self.sweep_len).small()))
            .child(row(cx, "Level", self.render_level(cx)))
            .child(row(cx, "From", number(cx, &self.freq_low, "Hz")))
            .child(row(cx, "To", number(cx, &self.freq_high, "Hz")))
            .child(row_with_info(
                cx,
                "Tail",
                tail_info(cx),
                number(cx, &self.tail, "ms"),
            ))
            .child(row_with_info(
                cx,
                "IR window",
                ir_window_info(cx),
                number(cx, &self.ir_length, "ms"),
            ))
    }

    /// Whether there is a choice what the phase counts from: a single speaker's own peak is the
    /// only time zero there is, without a loopback. Live, it is the delays found without one.
    fn has_phase_settings(&self) -> bool {
        let several = self.settings.outputs.iter().filter(|c| c.enabled).count() > 1;
        several && !self.settings.live || self.settings.loopback.is_some()
    }

    /// What the phase counts from, below the loopback that adds to the choice.
    fn render_phase(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let live = self.settings.live;
        let from_loopback = if live {
            self.settings.live_from_loopback
        } else {
            self.settings.time_zero() == TimeZero::Loopback
        };
        v_flex()
            .gap_2()
            .child(if live {
                with_info(
                    Checkbox::new("live-from-loopback")
                        .small()
                        .label("Phase from the loopback")
                        .checked(self.settings.live_from_loopback)
                        .on_change(cx.listener(|this, checked: &bool, _, cx| {
                            this.settings.live_from_loopback = *checked;
                            cx.notify();
                        })),
                    live_phase_info(cx),
                )
                .into_any_element()
            } else {
                row_with_info(
                    cx,
                    "Time zero",
                    time_zero_info(cx),
                    Select::new(&self.time_zero).small(),
                )
                .into_any_element()
            })
            .when(from_loopback, |this| {
                this.child(row_with_info(
                    cx,
                    "Travel time",
                    travel_info(cx),
                    number(cx, &self.travel, "ms"),
                ))
            })
    }
}

impl Render for Setup {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let problem = self.problem();
        let request = self.settings.request();
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .h(px(36.0))
                    .flex_shrink_0()
                    .px_2()
                    .gap_1()
                    .border_b_1()
                    .border_color(palette::border(cx))
                    .child(
                        Button::new("back")
                            .ghost()
                            .xsmall()
                            .icon(IconName::ArrowLeft)
                            .tooltip("Back to the measurements")
                            .on_click(cx.listener(|_, _, _, cx| cx.emit(SetupEvent::Close))),
                    )
                    .child(div().text_sm().font_medium().child("New measurement")),
            )
            .child(
                div().flex_1().min_h_0().child(
                    v_flex()
                        .id("setup-scroll")
                        .size_full()
                        .overflow_y_scrollbar()
                        .child(
                            v_flex()
                                .p_3()
                                .gap_2()
                                .child(self.render_mode(cx))
                                .when(!self.settings.live, |this| {
                                    this.child(row(
                                        cx,
                                        "Name",
                                        h_flex()
                                            .gap_2()
                                            .child(div().flex_1().child(
                                                Input::new(&self.name).small().when(
                                                    self.name_taken(),
                                                    |this| {
                                                        this.focus_ring(false)
                                                            .border_color(palette::error(cx))
                                                    },
                                                ),
                                            ))
                                            .when(self.name_taken(), |this| {
                                                this.child(name_clash(
                                                    "name-clash",
                                                    format!(
                                                        "There is a folder called “{}” already",
                                                        self.settings.name.trim()
                                                    ),
                                                    cx,
                                                ))
                                            }),
                                    ))
                                })
                                .child(row(cx, "Notes", Textarea::new(&self.notes).h(px(64.0))))
                                .child(section(cx, "Devices"))
                                .child(self.render_devices(cx))
                                .child(section(cx, "Speakers"))
                                .child(self.render_channels(true, cx))
                                .child(with_info(
                                    section(cx, "Microphones"),
                                    self.render_check_button(cx),
                                ))
                                .child(self.render_channels(false, cx))
                                .map(|this| {
                                    if self.settings.live {
                                        this.child(section(cx, "Noise"))
                                            .child(self.render_noise(cx))
                                    } else {
                                        this.child(section(cx, "Sweep"))
                                            .child(self.render_sweep(cx))
                                    }
                                })
                                .child(with_info(section(cx, "Loopback"), loopback_info(cx)))
                                .child(self.render_loopback(cx))
                                .when(self.has_phase_settings(), |this| {
                                    this.child(section(cx, "Phase"))
                                        .child(self.render_phase(cx))
                                }),
                        ),
                ),
            )
            .child(
                v_flex()
                    .flex_shrink_0()
                    .p_3()
                    .gap_2()
                    .border_t_1()
                    .border_color(palette::border(cx))
                    .child(
                        Button::new("start")
                            .primary()
                            .small()
                            .w_full()
                            .icon(IconName::Play)
                            .label(if self.settings.live {
                                "Start live"
                            } else {
                                "Start measurement"
                            })
                            .disabled(problem.is_some())
                            .on_click(cx.listener(|this, _, _, cx| this.start(cx))),
                    )
                    .map(|this| match problem {
                        Some(problem) => this.child(hint(cx, problem)),
                        None if !self.settings.simulated && !self.settings.live => {
                            this.child(hint(
                                cx,
                                format!(
                                    "Takes about {:.0} s. Keep it quiet.",
                                    request.duration().as_secs_f64()
                                ),
                            ))
                        }
                        None => this,
                    })
                    .when_some(self.error.clone(), |this, error| {
                        this.child(div().text_sm().text_color(palette::error(cx)).child(error))
                    }),
            )
    }
}

/// Keeps one name field per channel, filled with the channel's name.
fn sync_rows(
    rows: &mut Vec<ChannelRow>,
    channels: &[Channel],
    outputs: bool,
    window: &mut Window,
    cx: &mut Context<Setup>,
) {
    rows.truncate(channels.len());
    for (index, channel) in channels.iter().enumerate().skip(rows.len()) {
        let name = cx.new(|cx| InputState::new(window, cx).default_value(channel.name.clone()));
        let subscription = cx.subscribe_in(
            &name,
            window,
            move |this, input, event: &InputEvent, window, cx| {
                if !matches!(event, InputEvent::Change) {
                    return;
                }
                let channels = if outputs {
                    &mut this.settings.outputs
                } else {
                    &mut this.settings.inputs
                };
                if let Some(channel) = channels.get_mut(index) {
                    channel.name = input.read(cx).value().to_string();
                }
                this.edited[usize::from(!outputs)] = Some(index);
                this.update_time_zero(window, cx);
                // names that clash are marked
                cx.notify();
            },
        );
        rows.push(ChannelRow {
            name,
            _subscription: subscription,
        });
    }
}

/// How many noise periods to average, with how long that takes at `sample_rate`.
fn averaging_choices(sample_rate: u32) -> Vec<Choice<usize>> {
    let period = period_len(f64::from(sample_rate)) as f64 / f64::from(sample_rate);
    [1, 2, 4, 8]
        .into_iter()
        .map(|periods| Choice {
            title: format!(
                "{periods} period{} ({:.1} s)",
                if periods == 1 { "" } else { "s" },
                periods as f64 * period
            )
            .into(),
            value: periods,
        })
        .collect()
}

/// What the phase can count from: the peak of one of the speakers that take part, each
/// response's own, or the loopback if there is one.
fn time_zero_choices(outputs: &[Channel], loopback: bool) -> Vec<Choice<TimeZero>> {
    let speakers = outputs
        .iter()
        .enumerate()
        .filter(|(_, channel)| channel.enabled)
        .map(|(index, channel)| Choice {
            title: format!("Peak of {}", channel.name.trim()).into(),
            value: TimeZero::Speaker(index as u16),
        });
    let own = Choice {
        title: "Each response's own peak".into(),
        value: TimeZero::OwnPeak,
    };
    let loopback = loopback.then(|| Choice {
        title: "Loopback".into(),
        value: TimeZero::Loopback,
    });
    speakers.chain([own]).chain(loopback).collect()
}

/// The sweep lengths to choose from at `sample_rate`, as powers of two.
fn sweep_lengths(sample_rate: u32) -> Vec<Choice<u32>> {
    (14..=20)
        .map(|exponent| Choice {
            title: format!(
                "{:.1} s (2^{exponent})",
                (1u64 << exponent) as f64 / f64::from(sample_rate)
            )
            .into(),
            value: exponent,
        })
        .collect()
}

fn section(cx: &App, title: &'static str) -> impl IntoElement + use<> {
    div()
        .pt_3()
        .pb_1()
        .text_xs()
        .font_medium()
        .text_color(palette::text_muted(cx))
        .child(title)
}

/// A heading or check box with its info button at the right end.
fn with_info(control: impl IntoElement, info: impl IntoElement) -> impl IntoElement {
    h_flex()
        .gap_1()
        .child(div().flex_1().min_w_0().child(control))
        .child(div().flex_shrink_0().child(info))
}

// The cards below: short, what matters most in the first sentence, and every option there is.

fn levels_info(live: bool, cx: &App) -> impl IntoElement {
    let (aim, colors, turn) = if live {
        (
            "A peak between -30 and -6 dBFS at each mic while a speaker plays. Press play at a \
             speaker: it plays the noise of the measurement, at the same level.",
            "Green: -30 to -6, as it should be. Gray: quieter; check the coherence of the live \
             curves. Yellow: above -6, little headroom. Red: clipping.",
            "The input gain first, then the level, in small steps. Noise is quieter than a sweep \
             of the same level, but it plays all the time.",
        )
    } else {
        (
            "A peak between -20 and -6 dBFS at each mic while a speaker plays. Press play at a \
             speaker: it plays a short sweep like the measurement, at the same level.",
            "Green: -20 to -6, as it should be. Gray: quieter; a sweep in a quiet room still \
             works down to about -40. Yellow: above -6, little headroom. Red: clipping.",
            "The input gain first. Raise the level or the amplifier only if the mic stays too \
             quiet. A long sweep can get a bit louder than the test.",
        )
    };
    info_card(
        "levels-info",
        "Check levels",
        [
            (
                "Find your mic",
                "Tap it: the meter that moves is its input. Every input is metered, ticked or not.",
            ),
            ("What to aim for", aim),
            ("Colors", colors),
            ("What to turn", turn),
        ],
        cx,
    )
}

/// A bar for the level now and the peak held, colored by how good the peak is.
fn level_meter(meter: &Meter, live: bool, cx: &App) -> Div {
    let rating = Rating::of(meter.held_db, live);
    let color = match rating {
        Rating::Low => palette::text_placeholder(cx),
        Rating::Good => palette::success(cx),
        Rating::Hot => palette::warning(cx),
        Rating::Clipping => palette::error(cx),
    };
    // from -60 dBFS to full scale
    let filled = ((meter.level_db + 60.0) / 60.0).clamp(0.0, 1.0) as f32;
    h_flex()
        .flex_shrink_0()
        .gap_1()
        .child(
            div()
                .w(px(48.0))
                .h(px(6.0))
                .rounded(px(3.0))
                .overflow_hidden()
                .bg(palette::border(cx))
                .child(div().h_full().w(relative(filled)).bg(color)),
        )
        .child(
            div()
                .w(px(30.0))
                .text_xs()
                .text_right()
                .text_color(color)
                .child(match rating {
                    Rating::Clipping => "clip".to_string(),
                    _ if meter.held_db < -99.0 => "-∞".to_string(),
                    _ => format!("{:.0}", meter.held_db),
                }),
        )
}

fn loopback_info(cx: &App) -> impl IntoElement {
    info_card(
        "loopback-info",
        "Loopback",
        [
            (
                "What it does",
                "Measures the delay of your sound card and takes it out. It needs a cable from a \
                 free output to a free input.",
            ),
            (
                "When to use it",
                "To compare separate runs, or to see how long the sound really travels. To \
                 compare speakers within one run you don't need it.",
            ),
            (
                "Output and input",
                "The two ends of the cable. They can't be a speaker or microphone too.",
            ),
            (
                "Test cable",
                "Plays a short sweep on this output only. OK means the measurement will find the \
                 cable too.",
            ),
        ],
        cx,
    )
}

fn tail_info(cx: &App) -> impl IntoElement {
    info_card(
        "tail-info",
        "Tail",
        [
            (
                "What it does",
                "Keeps recording after each sweep, so the reverb isn't cut off. The device \
                 latency has to fit in too.",
            ),
            (
                "What to enter",
                "The latency plus the reverb time, or more. 1500 ms suits most rooms; take more \
                 for large or very reverberant ones. Longer only takes more time.",
            ),
        ],
        cx,
    )
}

fn ir_window_info(cx: &App) -> impl IntoElement {
    info_card(
        "ir-window-info",
        "IR window",
        [
            (
                "What it does",
                "Sets how much of the impulse response counts for the magnitude, phase and group \
                 delay. The room acoustics use the whole decay anyway.",
            ),
            (
                "Longer",
                "To see the room and the bass in detail: 500 ms resolves about 2 Hz. A good \
                 default.",
            ),
            (
                "Shorter",
                "To see the speaker with less of the room. The bass gets coarse: 20 ms resolves \
                 about 50 Hz only.",
            ),
        ],
        cx,
    )
}

fn time_zero_info(cx: &App) -> impl IntoElement {
    info_card(
        "time-zero-info",
        "Time zero",
        [
            (
                "What it does",
                "Sets the moment the phase and group delay count from. The magnitude stays the \
                 same.",
            ),
            (
                "Peak of a speaker",
                "To match speakers, e.g. a main and a sub. Their delay to each other stays \
                 visible. Pick one with a sharp peak: a main, not the sub.",
            ),
            (
                "Each response's own peak",
                "To judge one speaker by itself. The delay between speakers is removed, so \
                 don't align them with it.",
            ),
            (
                "Loopback",
                "To compare separate runs. Needs the loopback above; keep the mic and the travel \
                 time the same.",
            ),
        ],
        cx,
    )
}

fn live_phase_info(cx: &App) -> impl IntoElement {
    info_card(
        "live-phase-info",
        "Phase from the loopback",
        [
            (
                "Off",
                "For a single run, e.g. switching speakers on and off. Each mic's delay is found \
                 once and kept.",
            ),
            (
                "On",
                "To compare with another live run or a sweep. Keep the mic and the travel time \
                 the same. It also follows delay changes after dropouts.",
            ),
        ],
        cx,
    )
}

fn travel_info(cx: &App) -> impl IntoElement {
    info_card(
        "travel-info",
        "Travel time",
        [
            (
                "What it does",
                "Takes the sound's way to the mic out of the phase, so it wraps less and is \
                 easier to read. About 2.9 ms per meter.",
            ),
            (
                "What to enter",
                "The arrival time of your main speaker: the live panel and the info of a \
                 measurement (IR peak) show it with the loopback on. 0 leaves it all in.",
            ),
            (
                "When it matters",
                "When you compare runs: use the same value in all of them.",
            ),
        ],
        cx,
    )
}

/// A label with an info button, and its control.
fn row_with_info(
    cx: &App,
    label: &'static str,
    info: impl IntoElement,
    control: impl IntoElement,
) -> impl IntoElement {
    labeled(cx, h_flex().gap_0p5().child(label).child(info), control)
}

/// A label and its control.
fn row(cx: &App, label: &'static str, control: impl IntoElement) -> impl IntoElement {
    labeled(cx, label, control)
}

/// A label, as wide as all others so the controls line up, and its control.
fn labeled(cx: &App, label: impl IntoElement, control: impl IntoElement) -> impl IntoElement {
    h_flex()
        .gap_2()
        .child(
            div()
                .w(px(LABEL_WIDTH))
                .flex_shrink_0()
                .text_sm()
                .text_color(palette::text_muted(cx))
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(control))
}

fn number(cx: &App, input: &Entity<InputState>, unit: &'static str) -> impl IntoElement {
    Input::new(input).small().suffix(
        div()
            .text_xs()
            .text_color(palette::text_placeholder(cx))
            .child(unit),
    )
}

/// A red warning next to a name that is taken, saying by what.
pub fn name_clash(
    id: impl Into<ElementId>,
    message: impl Into<SharedString>,
    cx: &App,
) -> impl IntoElement {
    let message = message.into();
    div()
        .id(id.into())
        .flex_shrink_0()
        .child(
            gpui_kit::component::Icon::new(IconName::TriangleAlert)
                .small()
                .text_color(palette::error(cx)),
        )
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(message.clone()).build(window, cx)
        })
}

pub fn hint(cx: &App, text: impl Into<SharedString>) -> impl IntoElement {
    div()
        .text_xs()
        .text_color(palette::text_placeholder(cx))
        .child(text.into())
}

/// The name for the next measurement: the stem of `name` (`Living room` of `Living room 3`,
/// `Measurement` for a name without a number) with the number after the highest one `taken`
/// has with that stem, or 1.
pub fn next_name<'a>(name: &str, taken: impl IntoIterator<Item = &'a str>) -> String {
    let stem = match split_number(name) {
        Some((stem, _)) => stem,
        None => "Measurement",
    };
    let highest = taken
        .into_iter()
        .filter_map(split_number)
        .filter(|(s, _)| same_name(s, stem))
        .map(|(_, number)| number)
        .max()
        .unwrap_or(0);
    format!("{stem} {}", highest + 1)
}

/// `Living room 3` as `("Living room", 3)`.
fn split_number(name: &str) -> Option<(&str, u64)> {
    let (stem, number) = name.trim().rsplit_once(' ')?;
    Some((stem.trim_end(), number.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    // `gpui_kit::*` brings GPUI's test macro, which needs an app
    use core::prelude::v1::test;

    #[test]
    fn names_count_up() {
        assert_eq!(
            next_name("Measurement 3", ["Measurement 3"]),
            "Measurement 4"
        );
        assert_eq!(
            next_name("Living room 9", ["Living room 9", "Measurement 12"]),
            "Living room 10"
        );
        assert_eq!(
            next_name("Living room", ["Living room", "Measurement 1"]),
            "Measurement 2"
        );
        // the highest one counts, not the last one
        assert_eq!(
            next_name("Measurement 2", ["Measurement 5", "Measurement 2"]),
            "Measurement 6"
        );
    }

    #[test]
    fn numbers_start_over_when_all_are_gone() {
        assert_eq!(next_name("Measurement 4", []), "Measurement 1");
        assert_eq!(
            next_name("Measurement 4", ["Measurement 1"]),
            "Measurement 2"
        );
        assert_eq!(next_name("Kitchen 7", ["Measurement 3"]), "Kitchen 1");
    }

    #[test]
    fn the_speakers_taking_part_can_be_time_zero() {
        let mut settings = Settings::default();
        settings.sync_channels(3, 1);
        settings.outputs[2].enabled = true;
        settings.outputs[2].name = "Sub".into();
        let choices = time_zero_choices(&settings.outputs, false);
        let titles: Vec<&str> = choices.iter().map(|c| c.title.as_ref()).collect();
        assert_eq!(
            titles,
            [
                "Peak of Speaker 1",
                "Peak of Sub",
                "Each response's own peak"
            ]
        );
        assert_eq!(choices[1].value, TimeZero::Speaker(2));
        let choices = time_zero_choices(&settings.outputs, true);
        assert_eq!(choices.last().unwrap().value, TimeZero::Loopback);
    }

    #[test]
    fn sweep_lengths_are_powers_of_two() {
        let lengths = sweep_lengths(48_000);
        assert_eq!(lengths.first().unwrap().value, 14);
        assert_eq!(&*lengths[2].title, "1.4 s (2^16)");
    }
}
