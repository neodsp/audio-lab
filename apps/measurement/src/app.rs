//! The window: measurements on the left, the plots in tabs on the right.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use chrono::{DateTime, Local};
use gpui_kit::base::FocusableExt as _;
use gpui_kit::base::Selectable as _;
use gpui_kit::base::actions::{SelectDown, SelectUp};
use gpui_kit::component::button::{Button, ButtonGroup, ButtonVariant, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::color_picker::{ColorPicker, ColorPickerEvent, ColorPickerState};
use gpui_kit::component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_kit::component::menu::{ContextMenuExt as _, DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::notification::Notification;
use gpui_kit::component::popover::Popover;
use gpui_kit::component::progress::Progress;
use gpui_kit::component::radio::Radio;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{Select, SelectEvent, SelectItem as _, SelectState};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderScale, SliderState};
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, IndexPath, Sizable as _, StyledExt as _,
    TitleBar, WindowExt as _, h_flex, h_resizable, resizable_panel, v_flex, v_resizable,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::average::{self, Method};
use crate::curves::{Curves, impulse_points};
use crate::live::{self, Analysis, Live, LiveRequest, Status};
use crate::measure::same_name;
use crate::measure::{self, Job, Outcome, Response};
use crate::panes::{Panes, Side, Target};
use crate::plot::{FrequencyChanged, Links, Plot, PlotKind, Series, ToggleLink, Trace};
use crate::room::{self, Parameter};
use crate::session::{self, Imported};
use crate::setup::{Setup, SetupEvent, hint, name_clash, next_name};
use crate::theme::{self, ShownThemes, ThemeList, palette, trace_color};

actions!(
    measurement,
    [
        NewMeasurement,
        ShowMagnitude,
        ShowPhase,
        ShowGroupDelay,
        ShowImpulse,
        ShowRoom,
        OpenSession,
        SaveSession,
        SaveSessionAs,
        ImportImpulseResponses,
        Back
    ]
);

pub fn bind_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("ctrl-n", NewMeasurement, None),
        KeyBinding::new("alt-1", ShowMagnitude, None),
        KeyBinding::new("alt-2", ShowPhase, None),
        KeyBinding::new("alt-3", ShowGroupDelay, None),
        KeyBinding::new("alt-4", ShowImpulse, None),
        KeyBinding::new("alt-5", ShowRoom, None),
        KeyBinding::new("ctrl-o", OpenSession, None),
        KeyBinding::new("ctrl-s", SaveSession, None),
        KeyBinding::new("ctrl-shift-s", SaveSessionAs, None),
        KeyBinding::new("ctrl-i", ImportImpulseResponses, None),
        // out of the setup or the averaging; open menus, selects and dialogs take it first
        KeyBinding::new("escape", Back, Some("MeasurementApp")),
    ]);
}

#[derive(Clone, Copy, PartialEq)]
enum SideBar {
    Measurements,
    Setup,
    /// The list, with the measurements to average ticked, and how to average them.
    Average,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Tab {
    Magnitude,
    Phase,
    GroupDelay,
    Impulse,
    /// A room acoustics parameter per octave band.
    Room,
}

impl Tab {
    const ALL: [Tab; 5] = [
        Tab::Magnitude,
        Tab::Phase,
        Tab::GroupDelay,
        Tab::Impulse,
        Tab::Room,
    ];

    fn title(self) -> &'static str {
        match self {
            Tab::Magnitude => "Magnitude",
            Tab::Phase => "Phase",
            Tab::GroupDelay => "Group delay",
            Tab::Impulse => "Impulse response",
            Tab::Room => "Room acoustics",
        }
    }

    fn is_frequency(self) -> bool {
        self.frequency_index().is_some()
    }

    /// Which of the [`FREQUENCY_PLOTS`] it is, for their settings: magnitude 0, phase 1,
    /// group delay 2.
    fn frequency_index(self) -> Option<usize> {
        match self {
            Tab::Magnitude => Some(0),
            Tab::Phase => Some(1),
            Tab::GroupDelay => Some(2),
            Tab::Impulse | Tab::Room => None,
        }
    }

    /// What the plot shows, in easy words, for its info button.
    fn description(self) -> &'static str {
        match self {
            Tab::Magnitude => {
                "How loud each frequency arrives at the microphone, from deep bass on the left \
                 to high treble on the right, in dB. A flat line means all frequencies are \
                 equally loud; peaks are too loud, dips are missing. Smoothing averages over a \
                 part of an octave, closer to how the ear hears it."
            }
            Tab::Phase => {
                "How far each frequency is shifted in its cycle, from -180° to +180°, once the \
                 time the sound took to reach the microphone is taken out. For sweeps, that is \
                 up to the time zero chosen in the setup: the peak of one speaker for all of \
                 them, each response's own peak, or the loopback. A flat line at 0° means all frequencies \
                 arrive together, at the time zero. The jumps at ±180° are only where the curve wraps round, not a change in the sound."
            }
            Tab::GroupDelay => {
                "How much later each frequency arrives than the time zero, in ms: the slope of \
                 the phase. For sweeps, the time zero is chosen in the setup: the peak of one \
                 speaker, each response's own peak, or the loopback. A flat line means all frequencies arrive \
                 together. \
                 The bass usually comes later, from the speaker, a subwoofer or the room. Spikes \
                 at deep dips aren't real delays: there the sound cancels and the phase jumps."
            }
            Tab::Impulse => {
                "What the microphone picks up when the speaker plays a single, very short click, \
                 over the time since the recording started, or since the sound left the sound \
                 card if there is a loopback. The tall first peak is the direct \
                 sound, the smaller ones after it are reflections from walls, floor and ceiling, \
                 and then the reverb dies away."
            }
            Tab::Room => "",
        }
    }

    /// When to look at the plot, in easy words, for its info button.
    fn when_to_use(self) -> &'static str {
        match self {
            Tab::Magnitude => {
                "Start here: it is what most people mean by frequency response. Use it to find \
                 room modes (narrow peaks and dips in the bass), to compare speakers or \
                 positions, and to check a crossover or EQ. Smooth with 1/3 to 1/6 octave to \
                 judge the tonal balance, little or not at all to find narrow problems."
            }
            Tab::Phase => {
                "Use it to match speakers and subwoofers at the crossover: where both play, \
                 their phase should be close, else they partly cancel. That only works with \
                 curves that share a time zero: sweeps of one run at one mic, counted from the \
                 same speaker, live curves of one run with the same delay, or any counted \
                 from the loopback with the same travel time. From its own peak each, the \
                 delay between the speakers is missing. A speaker wired the wrong way round is \
                 180° off. Read it with the magnitude: where the level is low, the \
                 phase is mostly noise. Power and dB averages have no phase and aren't shown."
            }
            Tab::GroupDelay => {
                "Use it to see whether the bass is late or keeps ringing, e.g. from a bass \
                 reflex port, a subwoofer or room modes. Small delays are hard to hear; tens of \
                 ms in the bass can sound slow or boomy. Smooth with 1/6 octave or more, else \
                 the room makes it very noisy. Compare the arrival times of speakers only where \
                 they share a time zero, or in the impulse response."
            }
            Tab::Impulse => {
                "Use it to see when the sound arrives and to compare the delays between \
                 speakers, to find strong early reflections (spikes a few ms after the peak) \
                 and to see how long the room rings. A first peak pointing down means the \
                 polarity is inverted. Power and dB averages have none and aren't shown."
            }
            Tab::Room => "",
        }
    }

    /// The id of its info button.
    fn info_id(self) -> &'static str {
        match self {
            Tab::Magnitude => "magnitude-info",
            Tab::Phase => "phase-info",
            Tab::GroupDelay => "group-delay-info",
            Tab::Impulse => "impulse-info",
            Tab::Room => "room-parameter-info",
        }
    }

    /// Whether it needs a phase: power and dB averages have none.
    fn needs_phase(self) -> bool {
        matches!(self, Tab::Phase | Tab::GroupDelay | Tab::Impulse)
    }
}

/// How many frequency plots there are, with a smoothing each: magnitude, phase and group
/// delay.
const FREQUENCY_PLOTS: usize = 3;

/// The other frequency plots than `plot`, by [`Tab::frequency_index`].
fn other_frequency_plots(plot: usize) -> impl Iterator<Item = usize> {
    (0..FREQUENCY_PLOTS).filter(move |&other| other != plot)
}

/// The tabs whose plots run over frequency, whose axes can be linked.
const FREQUENCY_AXIS_TABS: [Tab; 4] = [Tab::Magnitude, Tab::Phase, Tab::GroupDelay, Tab::Room];

/// How a frequency plot is smoothed.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Smoothing {
    enabled: bool,
    /// 1/N octave.
    fractions: f64,
}

impl Smoothing {
    /// The 1/N octave to smooth with, or `None` for no smoothing.
    fn get(self) -> Option<f64> {
        self.enabled.then_some(self.fractions)
    }
}

/// A tab being dragged.
struct DraggedTab(Tab);

/// What follows the mouse while a tab is dragged.
struct TabGhost(&'static str);

impl Render for TabGhost {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px_4()
            .py_1p5()
            .text_sm()
            .bg(palette::tab_active(cx))
            .text_color(palette::text(cx))
            .border_1()
            .border_color(palette::border(cx))
            .rounded_sm()
            .shadow_md()
            .opacity(0.9)
            .child(self.0)
    }
}

/// Where a tab dragged over the plot of a pane would go.
#[derive(Clone, Copy)]
struct ContentDrop {
    pane: usize,
    target: Target<Tab>,
}

/// A folder of measurements: those taken together, one per speaker and mic, or whatever the
/// user moved into it. Only a name and notes: when and how its measurements were measured is
/// theirs, so they can move between folders.
struct Group {
    id: u64,
    name: SharedString,
    notes: Notes,
    expanded: bool,
    measurements: Vec<Measurement>,
}

/// What the user writes down about a measurement or a folder.
struct Notes {
    field: Entity<TextareaState>,
    _subscription: Subscription,
}

impl Notes {
    fn new(text: &str, window: &mut Window, cx: &mut Context<MeasurementApp>) -> Self {
        let field = cx.new(|cx| {
            TextareaState::new(window, cx)
                .placeholder("Add notes…")
                .default_value(text.to_string())
        });
        // the list shows which have notes
        let subscription = cx.subscribe(&field, |_, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        });
        Self {
            field,
            _subscription: subscription,
        }
    }

    fn text(&self, cx: &App) -> SharedString {
        self.field.read(cx).value()
    }
}

struct Measurement {
    id: u64,
    /// `speaker → mic`.
    name: SharedString,
    /// When it was measured: the start of the sweeps or the snapshot.
    measured: DateTime<Local>,
    /// How it was measured, a line each.
    about: Rc<[SharedString]>,
    /// The frequency range it was measured in, in Hz: outside of it there is nothing to show.
    range: (f64, f64),
    notes: Notes,
    /// `group · speaker → mic`, for the plots.
    full_name: SharedString,
    response: Response,
    visible: bool,
    color: Hsla,
    color_picker: Entity<ColorPickerState>,
    /// The color under the mouse in its open color picker, drawn instead of `color`.
    preview_color: Option<Hsla>,
    /// Whether its color picker is open: then its curve stands out.
    picking: bool,
    /// The frequency curves for the smoothings of the frequency plots, computed when first
    /// shown: one, or two if the plots are smoothed differently.
    curves: Vec<Rc<Curves>>,
    impulse: Rc<Vec<(f64, f64)>>,
    _subscriptions: [Subscription; 2],
}

impl Measurement {
    /// Names it after its response, in the folder `group`, and takes the impulse response to
    /// draw from it: after it was made, and whenever a live response changes.
    fn follow_response(&mut self, group: &str) {
        // an imported impulse response of one channel has no mic
        let short = if self.response.mic.is_empty() {
            self.response.speaker.clone()
        } else {
            format!("{} → {}", self.response.speaker, self.response.mic)
        };
        self.full_name = if short == group {
            short.clone()
        } else {
            format!("{group} · {short}")
        }
        .into();
        self.name = short.into();
        self.impulse = Rc::new(impulse_points(
            &self.response.impulse_response,
            self.response.start_time(),
        ));
    }
}

/// Something to do to the list.
#[derive(Clone, Copy)]
enum Action {
    DeleteGroup(u64),
    Delete(u64),
    /// Show only this measurement.
    Solo(u64),
    /// Move the measurement `id` into the folder `to`, or a new one.
    Move {
        id: u64,
        to: Option<u64>,
    },
}

/// How to average the shown measurements, while the side bar shows the averaging. Which
/// measurements are shown changes only for the averaging: closing it shows them as before.
struct Averaging {
    /// Which measurements were shown when the averaging opened, to show them so again.
    shown_before: Vec<(u64, bool)>,
    method: Method,
    /// The folder to put the average in, or `None` for a new one called `name`.
    target: Option<u64>,
    name: Entity<InputState>,
    /// The average is being computed.
    busy: bool,
}

/// What of a measurement to export.
#[derive(Clone, Copy)]
enum Export {
    /// WAV.
    ImpulseResponse,
    /// FRD text.
    FrequencyResponse,
    /// CSV.
    RoomAcoustics,
}

impl Export {
    fn extension(self) -> &'static str {
        match self {
            Export::ImpulseResponse => "wav",
            Export::FrequencyResponse => "frd",
            Export::RoomAcoustics => "csv",
        }
    }
}

/// The id of the live folder; the others count from 1.
const LIVE_GROUP: u64 = 0;
/// How often a running live measurement is analyzed.
const LIVE_UPDATE: Duration = Duration::from_millis(100);

/// A live measurement that runs, and its folder at the top of the list.
/// A folder whose name is being edited in the list.
struct Renaming {
    group: u64,
    field: Entity<InputState>,
    _subscription: Subscription,
}

/// When, how and within which frequency range something was measured.
#[derive(Clone)]
struct Measured {
    at: DateTime<Local>,
    about: Rc<[SharedString]>,
    /// In Hz.
    range: (f64, f64),
}

struct LiveRun {
    /// Tells this run's analyses from those of an earlier one that still finish.
    run: u64,
    live: Live,
    /// Since when, how and in which range it measures.
    how: Measured,
    /// One measurement per mic, updated with every analysis.
    group: Group,
    level: Entity<SliderState>,
    /// An analysis runs in the background; the next waits for it.
    analyzing: bool,
    status: Status,
    /// Why the last analysis failed.
    error: Option<String>,
    _ticker: Task<()>,
    _subscription: Subscription,
}

pub struct MeasurementApp {
    focus_handle: FocusHandle,
    groups: Vec<Group>,
    next_group_id: u64,
    next_measurement_id: u64,
    side_bar: SideBar,
    panes: Panes<Tab>,
    /// Where a tab dragged over a plot would go, to show it there.
    content_drop: Option<ContentDrop>,
    /// Counts the splits, so each starts with panes of equal size.
    splits: u32,
    /// The measurements under the mouse in the list, highlighted in the plots.
    highlight: Rc<[u64]>,
    /// The smoothing of the magnitude, phase and group delay plot, by
    /// [`Tab::frequency_index`].
    smoothing: [Smoothing; FREQUENCY_PLOTS],
    /// Whether the magnitude, phase and group delay plot are smoothed alike.
    link_smoothing: bool,
    /// The frequency plot whose smoothing was changed last, by [`Tab::frequency_index`]:
    /// linking smooths the others like it.
    last_smoothing_plot: usize,
    /// Whether the plots over frequency (magnitude, phase, group delay, room acoustics) show the
    /// same
    /// frequencies.
    link_frequency: bool,
    /// The plot over frequency that was moved or zoomed last: linking shows its frequencies
    /// in the others.
    last_frequency_plot: Tab,
    /// One per frequency plot, in its toolbar.
    smoothing_sliders: [Entity<SliderState>; FREQUENCY_PLOTS],
    /// What the room acoustics tab shows.
    room_parameter: Parameter,
    theme_select: Entity<SelectState<ThemeList>>,
    shown_themes: ShownThemes,
    setup: Entity<Setup>,
    magnitude: Entity<Plot>,
    phase: Entity<Plot>,
    group_delay: Entity<Plot>,
    impulse: Entity<Plot>,
    room: Entity<Plot>,
    job: Option<Job>,
    _job_task: Option<Task<()>>,
    live: Option<LiveRun>,
    renaming: Option<Renaming>,
    /// Counts the live runs.
    live_runs: u64,
    /// Below this coherence, live measurements and their snapshots aren't drawn.
    min_coherence: f64,
    /// One per frequency plot, like [`smoothing_sliders`](Self::smoothing_sliders); they
    /// always show the same value.
    coherence_sliders: [Entity<SliderState>; FREQUENCY_PLOTS],
    _ticker: Option<Task<()>>,
    /// Problems with single responses of the last measurement.
    warnings: Vec<String>,
    /// The folder the session was opened from or saved to last.
    session: Option<PathBuf>,
    /// How to average, while the side bar shows the averaging.
    averaging: Option<Averaging>,
    _subscriptions: Vec<Subscription>,
}

impl MeasurementApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let setup = cx.new(|cx| Setup::new(window, cx));
        let smoothing = 6.0;
        let smoothing_sliders = [(); FREQUENCY_PLOTS].map(|_| {
            cx.new(|_| {
                SliderState::new()
                    .min(1.0)
                    .max(48.0)
                    .step(1.0)
                    .scale(SliderScale::Logarithmic)
                    .default_value(smoothing as f32)
            })
        });
        let min_coherence = 0.5;
        let coherence_sliders = [(); FREQUENCY_PLOTS].map(|_| {
            cx.new(|_| {
                SliderState::new()
                    .min(0.0)
                    .max(1.0)
                    .step(0.05)
                    .default_value(min_coherence as f32)
            })
        });
        let themes = theme::choices(cx);
        let current = themes
            .iter()
            .position(|choice| *choice.value() == theme::current(cx));
        let (theme_list, shown_themes) = ThemeList::new(themes);
        let theme_select = cx.new(|cx| {
            SelectState::new(theme_list, current.map(IndexPath::new), window, cx).searchable(true)
        });
        let magnitude = cx.new(|_| Plot::new(PlotKind::Magnitude));
        let phase = cx.new(|_| Plot::new(PlotKind::Phase));
        let group_delay = cx.new(|_| Plot::new(PlotKind::GroupDelay));
        let mut subscriptions = vec![
            cx.subscribe(&theme_select, |_, _, event: &SelectEvent<_>, cx| {
                if let SelectEvent::Confirm(Some(name)) = event {
                    theme::select(name, cx);
                }
            }),
            // closed without choosing: back to the theme from before the preview
            cx.subscribe(&theme_select, |_, _, _: &DismissEvent, cx| {
                theme::end_preview(cx)
            }),
            cx.subscribe_in(
                &setup,
                window,
                |this, _, event: &SetupEvent, window, cx| match event {
                    SetupEvent::Start(request) => this.start(request.clone(), window, cx),
                    SetupEvent::StartLive(request) => this.start_live(request.clone(), window, cx),
                    SetupEvent::Check(output) => this.start_check(*output, cx),
                    SetupEvent::Close => {
                        this.show_side_bar(SideBar::Measurements, cx);
                        cx.notify();
                    }
                },
            ),
        ];
        let room = cx.new(|_| Plot::new(PlotKind::Room(Parameter::T30)));
        // the axes start linked, so all start at the frequencies of the magnitude
        let x = magnitude.read(cx).frequency();
        for plot in [&group_delay, &room] {
            plot.update(cx, |plot, cx| plot.link_frequency(x, cx));
        }
        for (tab, plot) in [
            (Tab::Magnitude, &magnitude),
            (Tab::Phase, &phase),
            (Tab::GroupDelay, &group_delay),
            (Tab::Room, &room),
        ] {
            subscriptions.push(cx.subscribe(plot, move |this, _, FrequencyChanged(x), cx| {
                this.frequency_changed(tab, *x, cx)
            }));
            // the links are set in each one's right-click menu
            subscriptions.push(cx.subscribe_in(
                plot,
                window,
                |this, _, event: &ToggleLink, window, cx| match event {
                    ToggleLink::Frequency => this.set_link_frequency(!this.link_frequency, cx),
                    ToggleLink::Smoothing => {
                        this.set_link_smoothing(!this.link_smoothing, window, cx)
                    }
                },
            ));
        }
        for plot in 0..FREQUENCY_PLOTS {
            subscriptions.push(cx.subscribe_in(
                &coherence_sliders[plot],
                window,
                move |this, _, event: &SliderEvent, window, cx| {
                    let (SliderEvent::Change(value) | SliderEvent::Release(value)) = event;
                    let value = f64::from(value.start());
                    if value != this.min_coherence {
                        this.min_coherence = value;
                        for other in other_frequency_plots(plot) {
                            this.coherence_sliders[other].update(cx, |slider, cx| {
                                slider.set_value(value as f32, window, cx)
                            });
                        }
                        this.refresh_plots(cx);
                    }
                },
            ));
            subscriptions.push(cx.subscribe_in(
                &smoothing_sliders[plot],
                window,
                move |this, _, event: &SliderEvent, window, cx| {
                    let (SliderEvent::Change(value) | SliderEvent::Release(value)) = event;
                    let value = f64::from(value.start()).round();
                    if value != this.smoothing[plot].fractions {
                        this.smoothing[plot].fractions = value;
                        this.last_smoothing_plot = plot;
                        if this.link_smoothing {
                            for other in other_frequency_plots(plot) {
                                this.smoothing[other].fractions = value;
                                this.smoothing_sliders[other].update(cx, |slider, cx| {
                                    slider.set_value(value as f32, window, cx)
                                });
                            }
                        }
                        this.refresh_plots(cx);
                    }
                },
            ));
        }
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let (link_frequency, link_smoothing) = (true, true);
        Self::show_links(
            [&magnitude, &phase, &group_delay, &room],
            link_frequency,
            link_smoothing,
            cx,
        );
        Self {
            focus_handle,
            groups: Vec::new(),
            next_group_id: 1,
            next_measurement_id: 1,
            side_bar: SideBar::Measurements,
            panes: Panes::new(Tab::ALL.to_vec()),
            content_drop: None,
            splits: 0,
            highlight: Rc::new([]),
            smoothing: [Smoothing {
                enabled: true,
                fractions: smoothing,
            }; FREQUENCY_PLOTS],
            link_smoothing,
            last_smoothing_plot: 0,
            link_frequency,
            last_frequency_plot: Tab::Magnitude,
            smoothing_sliders,
            room_parameter: Parameter::T30,
            theme_select,
            shown_themes,
            setup,
            magnitude,
            phase,
            group_delay,
            impulse: cx.new(|_| Plot::new(PlotKind::Impulse)),
            room,
            job: None,
            _job_task: None,
            live: None,
            renaming: None,
            live_runs: 0,
            min_coherence,
            coherence_sliders,
            _ticker: None,
            warnings: Vec::new(),
            session: None,
            averaging: None,
            _subscriptions: subscriptions,
        }
    }

    /// The smoothing of the frequency plot `tab`; `None` for no smoothing, and for the other
    /// tabs.
    fn smoothing(&self, tab: Tab) -> Option<f64> {
        tab.frequency_index()
            .and_then(|index| self.smoothing[index].get())
    }

    /// The smoothings of the frequency plots, each once.
    fn smoothings(&self) -> Vec<Option<f64>> {
        let mut smoothings = Vec::new();
        for smoothing in self.smoothing.map(Smoothing::get) {
            if !smoothings.contains(&smoothing) {
                smoothings.push(smoothing);
            }
        }
        smoothings
    }

    /// Shows in the right-click menus of the plots over frequency what is linked: magnitude,
    /// phase, group delay and room acoustics in that order. Room acoustics aren't smoothed.
    fn show_links(
        plots: [&Entity<Plot>; FREQUENCY_AXIS_TABS.len()],
        frequency: bool,
        smoothing: bool,
        cx: &mut Context<Self>,
    ) {
        for (plot, smoothed) in plots.into_iter().zip([true, true, true, false]) {
            let links = Links {
                frequency,
                smoothing: smoothed.then_some(smoothing),
            };
            plot.update(cx, |plot, cx| plot.set_links(links, cx));
        }
    }

    fn update_links(&self, cx: &mut Context<Self>) {
        Self::show_links(
            [&self.magnitude, &self.phase, &self.group_delay, &self.room],
            self.link_frequency,
            self.link_smoothing,
            cx,
        );
    }

    /// Links or unlinks the smoothing of the magnitude, phase and group delay plot. Linking
    /// smooths all like the one changed last.
    fn set_link_smoothing(&mut self, link: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.link_smoothing = link;
        self.update_links(cx);
        if link {
            let from = self.last_smoothing_plot;
            let value = self.smoothing[from].fractions as f32;
            for other in other_frequency_plots(from) {
                self.smoothing[other] = self.smoothing[from];
                self.smoothing_sliders[other]
                    .update(cx, |slider, cx| slider.set_value(value, window, cx));
            }
            self.refresh_plots(cx);
        }
        cx.notify();
    }

    /// Links or unlinks the frequency axes of the plots over frequency. Linking shows the
    /// frequencies of the one moved last in all.
    fn set_link_frequency(&mut self, link: bool, cx: &mut Context<Self>) {
        self.link_frequency = link;
        self.update_links(cx);
        if link {
            let from = self.last_frequency_plot;
            let x = self.plot(from).read(cx).frequency();
            self.follow_frequency(from, x, cx);
        }
        cx.notify();
    }

    /// The plot `from` was moved to the frequencies `x` (log10 Hz): it is the one to follow,
    /// and while the axes are linked, the other plots over frequency show them too.
    fn frequency_changed(&mut self, from: Tab, x: (f64, f64), cx: &mut Context<Self>) {
        self.last_frequency_plot = from;
        if self.link_frequency {
            self.follow_frequency(from, x, cx);
        }
    }

    /// Shows the frequencies `x` in the plots over frequency other than `from`.
    fn follow_frequency(&self, from: Tab, x: (f64, f64), cx: &mut Context<Self>) {
        for tab in FREQUENCY_AXIS_TABS.into_iter().filter(|&tab| tab != from) {
            self.plot(tab)
                .update(cx, |plot, cx| plot.link_frequency(x, cx));
        }
    }

    /// The live folder while live runs, then the others.
    fn all_groups(&self) -> impl Iterator<Item = &Group> {
        self.live.iter().map(|run| &run.group).chain(&self.groups)
    }

    fn all_groups_mut(&mut self) -> impl Iterator<Item = &mut Group> {
        self.live
            .iter_mut()
            .map(|run| &mut run.group)
            .chain(&mut self.groups)
    }

    fn num_measurements(&self) -> usize {
        self.groups.iter().map(|g| g.measurements.len()).sum()
    }

    fn num_visible(&self) -> usize {
        self.all_groups()
            .flat_map(|g| &g.measurements)
            .filter(|m| m.visible)
            .count()
    }

    /// Previews the theme under the theme select's keyboard cursor. Meant for an arrow key on
    /// its way to the select, so it waits until the select has moved the cursor.
    fn theme_cursor_preview(&self) -> impl Fn(&mut App) + 'static {
        let select = self.theme_select.downgrade();
        let shown = self.shown_themes.clone();
        move |cx| {
            let select = select.clone();
            let shown = shown.clone();
            cx.defer(move |cx| {
                let Ok(row) = select.read_with(cx, |select, cx| select.selected_index(cx)) else {
                    return;
                };
                shown.preview(row, cx);
            });
        }
    }

    /// Runs `request` in the background, and a timer for the progress bar.
    fn start(&mut self, request: measure::Request, window: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() {
            return;
        }
        // the sweep needs the device
        self.stop_live(cx);
        self.setup.update(cx, |setup, cx| setup.set_error(None, cx));
        let job = Job::new(request.clone());
        let cancel = job.cancel();
        self.job = Some(job);
        let work = cx.background_spawn(async move { measure::run(&request, &cancel) });
        self._job_task = Some(cx.spawn_in(window, async move |this, cx| {
            let result = work.await;
            this.update_in(cx, |this, window, cx| this.finish(result, window, cx))
                .ok();
        }));
        // redraws the progress until the measurement is done
        self._ticker = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    break;
                }
            }
        }));
        cx.notify();
    }

    /// Picks up a finished measurement and goes back to the list.
    fn finish(
        &mut self,
        result: Result<Outcome, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(job) = self.job.take() else { return };
        self._ticker = None;
        if job.is_stopped() {
            // back to the setup as it was, notes included, to start again
            cx.notify();
            return;
        }
        match result {
            Ok(outcome) => {
                // no name, or one a folder got while it measured: the next free number
                let name = self.setup.read(cx).name();
                let taken = self.group_names();
                let name = if name.is_empty() || taken.iter().any(|t| same_name(t, &name)) {
                    next_name(&name, taken.iter().map(|n| n.as_ref()))
                } else {
                    name
                };
                let range = (job.request.range.start, job.request.range.end);
                let about = job.request.describe();
                // written while setting it up
                let notes = self
                    .setup
                    .update(cx, |setup, cx| setup.take_notes(window, cx));
                self.add_group(
                    name,
                    range,
                    about,
                    job.started_at,
                    &notes,
                    outcome.responses,
                    window,
                    cx,
                );
                self.warnings = outcome.warnings;
                self.show_side_bar(SideBar::Measurements, cx);
                let taken = self.group_names();
                self.setup.update(cx, |setup, cx| {
                    setup.count_up(taken.iter().map(|n| n.as_ref()), window, cx)
                });
            }
            Err(error) => self
                .setup
                .update(cx, |setup, cx| setup.set_error(Some(error), cx)),
        }
        self.refresh_plots(cx);
    }

    /// Adds a folder `name` with the `responses`, measured at `measured` within `range` (Hz)
    /// as `about` tells, with `notes`.
    #[allow(clippy::too_many_arguments)]
    fn add_group(
        &mut self,
        name: String,
        range: (f64, f64),
        about: Vec<String>,
        measured: DateTime<Local>,
        notes: &str,
        responses: Vec<Response>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let about: Rc<[SharedString]> = about.into_iter().map(Into::into).collect();
        let how = Measured {
            at: measured,
            about,
            range,
        };
        let measurements = responses
            .into_iter()
            .map(|response| self.new_measurement_of(response, &name, &how, None, "", window, cx))
            .collect();
        self.groups.push(Group {
            id: self.next_group_id,
            name: name.into(),
            notes: Notes::new(notes, window, cx),
            expanded: true,
            measurements,
        });
        self.next_group_id += 1;
    }

    /// A measurement of `response` in the folder `group`, measured as `how` tells, with
    /// `notes`, in `color` or one of its own.
    #[allow(clippy::too_many_arguments)]
    fn new_measurement_of(
        &mut self,
        response: Response,
        group: &str,
        how: &Measured,
        color: Option<Hsla>,
        notes: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Measurement {
        let id = self.next_measurement_id;
        self.next_measurement_id += 1;
        let color = color.unwrap_or_else(|| trace_color(id as usize - 1));
        let color_picker = cx.new(|cx| ColorPickerState::new(window, cx).default_value(color));
        let subscription = cx.subscribe(
            &color_picker,
            move |this, _, event: &ColorPickerEvent, cx| {
                let ColorPickerEvent::Change(Some(color)) = event else {
                    return;
                };
                if let Some(m) = this.measurement_mut(id) {
                    m.color = *color;
                }
                this.refresh_plots(cx);
            },
        );
        // while its picker is open, the curve stands out and shows the color under the mouse
        let preview = cx.observe(&color_picker, move |this, picker, cx| {
            let picker = picker.read(cx);
            let open = picker.is_open();
            let shown = picker.preview().filter(|_| open);
            let Some(m) = this.measurement_mut(id) else {
                return;
            };
            let changed = m.preview_color != shown;
            m.preview_color = shown;
            if m.picking != open {
                m.picking = open;
                this.hover_measurements(Rc::new([id]), open, cx);
            }
            if changed {
                this.refresh_plots(cx);
            }
        });
        let mut measurement = Measurement {
            id,
            measured: how.at,
            about: how.about.clone(),
            range: how.range,
            notes: Notes::new(notes, window, cx),
            full_name: SharedString::default(),
            name: SharedString::default(),
            impulse: Rc::default(),
            response,
            visible: true,
            color,
            color_picker,
            preview_color: None,
            picking: false,
            curves: Vec::new(),
            _subscriptions: [subscription, preview],
        };
        measurement.follow_response(group);
        measurement
    }

    fn measurement_mut(&mut self, id: u64) -> Option<&mut Measurement> {
        self.all_groups_mut()
            .flat_map(|g| &mut g.measurements)
            .find(|m| m.id == id)
    }

    /// Plays noise and analyzes what the mics hear until stopped, in the live folder.
    fn start_live(&mut self, request: LiveRequest, window: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() {
            return;
        }
        self.stop_live(cx);
        let range = request.range();
        let level_db = request.level_db;
        let about = request.describe(level_db);
        let live = match Live::start(request) {
            Ok(live) => live,
            Err(error) => {
                self.setup
                    .update(cx, |setup, cx| setup.set_error(Some(error), cx));
                return;
            }
        };
        // written while setting it up; editable in the live box while it runs
        let notes = self
            .setup
            .update(cx, |setup, cx| setup.take_notes(window, cx));
        self.live_runs += 1;
        let run = self.live_runs;
        let level = cx.new(|_| {
            SliderState::new()
                .min(-60.0)
                .max(0.0)
                .step(1.0)
                .default_value(level_db as f32)
        });
        let subscription = cx.subscribe(&level, |this, _, event: &SliderEvent, cx| {
            let (SliderEvent::Change(value) | SliderEvent::Release(value)) = event;
            if let Some(run) = &this.live {
                run.live.set_level(f64::from(value.start()));
            }
            cx.notify();
        });
        let ticker = cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor().timer(LIVE_UPDATE).await;
                if this
                    .update_in(cx, |this, window, cx| this.live_tick(window, cx))
                    .is_err()
                {
                    break;
                }
            }
        });
        self.live = Some(LiveRun {
            run,
            live,
            how: Measured {
                at: Local::now(),
                about: about.into_iter().map(Into::into).collect(),
                range,
            },
            group: Group {
                id: LIVE_GROUP,
                name: "Live".into(),
                notes: Notes::new(&notes, window, cx),
                expanded: true,
                measurements: Vec::new(),
            },
            level,
            analyzing: false,
            status: Status::default(),
            error: None,
            _ticker: ticker,
            _subscription: subscription,
        });
        self.show_side_bar(SideBar::Measurements, cx);
        cx.notify();
    }

    fn stop_live(&mut self, cx: &mut Context<Self>) {
        let Some(run) = self.live.take() else { return };
        run.live.stop();
        self.refresh_plots(cx);
    }

    /// Starts analyzing the latest recording, unless the last analysis still runs.
    fn live_tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let smoothings = self.smoothings();
        let Some(run) = &mut self.live else { return };
        run.status = run.live.status();
        if let Some(error) = run.status.error.take() {
            self.warnings = vec![format!("Live stopped: {error}")];
            self.stop_live(cx);
            return;
        }
        if run.analyzing {
            return;
        }
        let Some(recording) = run.live.take(smoothings) else {
            return;
        };
        run.analyzing = true;
        let id = run.run;
        cx.spawn_in(window, async move |this, cx| {
            let analysis = cx
                .background_spawn(async move { live::analyze(recording) })
                .await;
            this.update_in(cx, |this, window, cx| {
                this.live_analyzed(id, analysis, window, cx)
            })
            .ok();
        })
        .detach();
    }

    /// Shows a live analysis in the live folder.
    fn live_analyzed(
        &mut self,
        id: u64,
        analysis: Result<Analysis, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(run) = self.live.as_mut().filter(|run| run.run == id) else {
            return;
        };
        run.analyzing = false;
        let analysis = match analysis {
            Ok(analysis) => analysis,
            Err(error) => {
                run.error = Some(error);
                cx.notify();
                return;
            }
        };
        run.error = None;
        run.live.loopback = analysis.loopback;
        // an analysis that started before "Find delays" still has the old ones
        if run.live.delays_ms.is_none() && analysis.found_delays {
            run.live.delays_ms = Some(analysis.delays_ms);
        }
        if run.group.measurements.len() != analysis.responses.len() {
            let how = run.how.clone();
            let measurements = analysis
                .responses
                .into_iter()
                .map(|response| {
                    self.new_measurement_of(response, "Live", &how, None, "", window, cx)
                })
                .collect();
            if let Some(run) = &mut self.live {
                run.group.measurements = measurements;
            }
        } else {
            for ((m, response), curves) in run
                .group
                .measurements
                .iter_mut()
                .zip(analysis.responses)
                .zip(analysis.curves)
            {
                m.response = response;
                m.follow_response("Live");
                // made with the smoothings of the time; if they changed meanwhile, they're
                // made again
                m.curves = curves.into_iter().map(Rc::new).collect();
            }
        }
        self.refresh_plots(cx);
    }

    /// Keeps the live curves as they are now, in a folder of their own.
    fn snapshot(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(run) = &self.live else { return };
        let responses: Vec<Response> = run
            .group
            .measurements
            .iter()
            .map(|m| m.response.clone())
            .collect();
        if responses.is_empty() {
            return;
        }
        let range = run.how.range;
        let level_db = f64::from(run.level.read(cx).value().start());
        let about = run.live.request.describe(level_db);
        // what was written about the live curves goes with them
        let folder_notes = run.group.notes.text(cx);
        let notes: Vec<SharedString> = run
            .group
            .measurements
            .iter()
            .map(|m| m.notes.text(cx))
            .collect();
        let taken = self.group_names();
        let name = next_name("Snapshot 1", taken.iter().map(|n| n.as_ref()));
        self.add_group(
            name,
            range,
            about,
            Local::now(),
            &folder_notes,
            responses,
            window,
            cx,
        );
        if let Some(group) = self.groups.last() {
            for (m, text) in group.measurements.iter().zip(notes) {
                m.notes
                    .field
                    .update(cx, |field, cx| field.set_value(text, window, cx));
            }
        }
        // the setup checks new names against it
        let taken = self.group_names();
        self.setup.update(cx, |setup, cx| {
            setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
        });
        self.refresh_plots(cx);
    }

    fn group_names(&self) -> Vec<SharedString> {
        self.groups.iter().map(|group| group.name.clone()).collect()
    }

    /// `name`, or if a folder has it, the first `name 2`, `name 3`… that none has.
    fn unique_group_name(&self, name: &str) -> String {
        let taken = self.group_names();
        let free = |candidate: &str| !taken.iter().any(|t| same_name(t, candidate));
        if free(name) {
            return name.to_string();
        }
        (2..)
            .map(|n| format!("{name} {n}"))
            .find(|candidate| free(candidate))
            .expect("some number is free")
    }

    /// The name of the session: its folder's.
    fn session_name(&self) -> Option<String> {
        let path = self.session.as_ref()?;
        Some(path.file_name()?.to_string_lossy().into_owned())
    }

    /// Where file dialogs start: next to the session, else the home folder.
    fn dialog_dir(&self) -> PathBuf {
        self.session
            .as_ref()
            .and_then(|path| path.parent())
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .unwrap_or_default()
    }

    /// The folders as they are saved; the live one isn't.
    fn saved_folders(&self, cx: &App) -> Vec<session::Folder> {
        self.groups
            .iter()
            .map(|group| session::Folder {
                name: group.name.to_string(),
                notes: group.notes.text(cx).to_string(),
                expanded: group.expanded,
                measurements: group
                    .measurements
                    .iter()
                    .map(|m| session::Saved {
                        response: m.response.clone(),
                        measured: m.measured,
                        about: m.about.iter().map(ToString::to_string).collect(),
                        range: m.range,
                        notes: m.notes.text(cx).to_string(),
                        visible: self.shown_outside_averaging(m),
                        color: m.color,
                    })
                    .collect(),
            })
            .collect()
    }

    /// Saves to the session's folder, or asks for one the first time.
    fn save_session(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.session.clone() {
            Some(dir) => self.save_session_to(dir, window, cx),
            None => self.save_session_as(window, cx),
        }
    }

    /// Asks for a new folder to save the session in.
    fn save_session_as(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = self.session_name().unwrap_or_else(|| "Session".into());
        let chosen = cx.prompt_for_new_path(&self.dialog_dir(), Some(&name));
        cx.spawn_in(window, async move |this, cx| {
            let path = chosen.await;
            this.update_in(cx, |this, window, cx| match path {
                Ok(Ok(Some(path))) => this.save_session_to(path, window, cx),
                Ok(Err(error)) => notify_error(format!("No file dialog: {error}"), window, cx),
                _ => {}
            })
            .ok();
        })
        .detach();
    }

    fn save_session_to(&mut self, dir: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let folders = self.saved_folders(cx);
        let target = dir.clone();
        let saving = cx.background_spawn(async move { session::save(&target, &folders) });
        cx.spawn_in(window, async move |this, cx| {
            let result = saving.await;
            this.update_in(cx, |this, window, cx| match result {
                Ok(()) => {
                    this.session = Some(dir);
                    let name = this.session_name().unwrap_or_default();
                    window.push_notification(Notification::success(format!("Saved “{name}”.")), cx);
                    cx.notify();
                }
                Err(error) => notify_error(error, window, cx),
            })
            .ok();
        })
        .detach();
    }

    /// Asks for a session folder to open instead of the measurements in the list.
    fn open_session(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() {
            notify_error("Wait for the measurement to finish.".into(), window, cx);
            return;
        }
        let chosen = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Open".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let paths = chosen.await;
            this.update_in(cx, |this, window, cx| match paths {
                Ok(Ok(Some(paths))) => {
                    if let Some(path) = paths.into_iter().next() {
                        this.confirm_open(path, window, cx)
                    }
                }
                Ok(Err(error)) => notify_error(format!("No file dialog: {error}"), window, cx),
                _ => {}
            })
            .ok();
        })
        .detach();
    }

    /// Opens the session at `path`, after asking if it replaces measurements.
    fn confirm_open(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let count = self.num_measurements();
        if count == 0 {
            self.load_session(path, window, cx);
            return;
        }
        let dir = session::session_dir(&path);
        let name = dir.file_name().map_or_else(
            || dir.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let description = format!(
            "The {count} measurement{} in the list will be replaced. Save them first to keep them.",
            if count == 1 { "" } else { "s" }
        );
        let app = cx.entity();
        window.open_alert_dialog(cx, move |alert, _, _| {
            let (app, path) = (app.clone(), path.clone());
            alert
                .title(format!("Open “{name}”?"))
                .description(description.clone())
                .confirm()
                .ok_text("Open")
                .on_ok(move |_, window, cx| {
                    let path = path.clone();
                    app.update(cx, |this, cx| this.load_session(path, window, cx));
                    true
                })
        });
    }

    fn load_session(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let dir = session::session_dir(&path);
        let source = dir.clone();
        let loading = cx.background_spawn(async move { session::load(&source) });
        cx.spawn_in(window, async move |this, cx| {
            let result = loading.await;
            this.update_in(cx, |this, window, cx| match result {
                Ok(folders) => this.replace_session(dir, folders, window, cx),
                Err(error) => notify_error(error, window, cx),
            })
            .ok();
        })
        .detach();
    }

    /// Shows the session `folders`, saved in `dir`, instead of the measurements in the list.
    fn replace_session(
        &mut self,
        dir: PathBuf,
        folders: Vec<session::Folder>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.job.is_some() {
            notify_error("Wait for the measurement to finish.".into(), window, cx);
            return;
        }
        self.stop_live(cx);
        // its measurements are gone
        self.averaging = None;
        self.groups.clear();
        self.warnings.clear();
        for folder in folders {
            let mut measurements = Vec::new();
            for saved in folder.measurements {
                let how = Measured {
                    at: saved.measured,
                    about: saved.about.into_iter().map(Into::into).collect(),
                    range: saved.range,
                };
                let mut m = self.new_measurement_of(
                    saved.response,
                    &folder.name,
                    &how,
                    Some(saved.color),
                    &saved.notes,
                    window,
                    cx,
                );
                m.visible = saved.visible;
                measurements.push(m);
            }
            self.groups.push(Group {
                id: self.next_group_id,
                name: folder.name.into(),
                notes: Notes::new(&folder.notes, window, cx),
                expanded: folder.expanded,
                measurements,
            });
            self.next_group_id += 1;
        }
        self.session = Some(dir);
        self.show_side_bar(SideBar::Measurements, cx);
        // the setup checks new names against them
        let taken = self.group_names();
        self.setup.update(cx, |setup, cx| {
            setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
        });
        self.refresh_plots(cx);
    }

    /// Asks for impulse response files and adds a folder for each.
    fn import_impulse_responses(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Import".into()),
        });
        let ir_length = self.setup.read(cx).ir_length();
        cx.spawn_in(window, async move |this, cx| {
            let paths = match chosen.await {
                Ok(Ok(Some(paths))) => paths,
                Ok(Err(error)) => {
                    this.update_in(cx, |_, window, cx| {
                        notify_error(format!("No file dialog: {error}"), window, cx)
                    })
                    .ok();
                    return;
                }
                _ => return,
            };
            let imported = cx
                .background_spawn(async move {
                    paths
                        .iter()
                        .map(|path| session::import_file(path, ir_length))
                        .collect::<Vec<_>>()
                })
                .await;
            this.update_in(cx, |this, window, cx| {
                this.add_imported(imported, window, cx)
            })
            .ok();
        })
        .detach();
    }

    fn add_imported(
        &mut self,
        imported: Vec<Result<Imported, String>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.close_averaging(cx);
        let mut warnings = Vec::new();
        for file in imported {
            let file = match file {
                Ok(file) => file,
                Err(error) => {
                    warnings.push(error);
                    continue;
                }
            };
            warnings.extend(file.outcome.warnings);
            if file.outcome.responses.is_empty() {
                warnings.push(format!("{}: no impulse response found", file.name));
                continue;
            }
            let name = self.unique_group_name(&file.name);
            self.add_group(
                name,
                file.range,
                file.about,
                file.measured,
                "",
                file.outcome.responses,
                window,
                cx,
            );
        }
        self.warnings = warnings;
        self.show_side_bar(SideBar::Measurements, cx);
        let taken = self.group_names();
        self.setup.update(cx, |setup, cx| {
            setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
        });
        self.refresh_plots(cx);
    }

    /// The measurements `ids`, in the order of the list.
    fn measurements_of(&self, ids: &[u64]) -> Vec<&Measurement> {
        self.all_groups()
            .flat_map(|g| &g.measurements)
            .filter(|m| ids.contains(&m.id))
            .collect()
    }

    /// Shows the averaging in the side bar: the shown measurements are averaged.
    fn open_averaging(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() {
            return;
        }
        let taken = self.group_names();
        let default = next_name("Average 1", taken.iter().map(|n| n.as_ref()));
        let name = cx.new(|cx| InputState::new(window, cx).default_value(default));
        let shown_before = self
            .all_groups()
            .flat_map(|g| &g.measurements)
            .map(|m| (m.id, m.visible))
            .collect();
        self.averaging = Some(Averaging {
            shown_before,
            method: Method::Power,
            target: None,
            name,
            busy: false,
        });
        self.show_side_bar(SideBar::Average, cx);
        cx.notify();
    }

    /// Escape: from the setup or the averaging back to the list. Elsewhere it is left to others.
    fn go_back(&mut self, cx: &mut Context<Self>) {
        // a running measurement shows its progress, which has a stop button of its own
        if self.job.is_some() {
            cx.propagate();
            return;
        }
        match self.side_bar {
            SideBar::Setup => {
                self.show_side_bar(SideBar::Measurements, cx);
                cx.notify();
            }
            SideBar::Average => self.close_averaging(cx),
            SideBar::Measurements => cx.propagate(),
        }
    }

    /// Back to the list, with the measurements shown as before the averaging.
    fn close_averaging(&mut self, cx: &mut Context<Self>) {
        if let Some(averaging) = self.averaging.take() {
            for (id, visible) in averaging.shown_before {
                if let Some(m) = self.measurement_mut(id) {
                    m.visible = visible;
                }
            }
        }
        if self.side_bar == SideBar::Average {
            self.show_side_bar(SideBar::Measurements, cx);
        }
        self.refresh_plots(cx);
    }

    /// Whether the measurement `m` is shown outside of the averaging, which shows its own.
    fn shown_outside_averaging(&self, m: &Measurement) -> bool {
        self.averaging
            .as_ref()
            .and_then(|a| a.shown_before.iter().find(|(id, _)| *id == m.id))
            .map_or(m.visible, |(_, visible)| *visible)
    }

    /// The measurements shown in the plots, in the order of the list: those to average.
    fn shown_ids(&self) -> Vec<u64> {
        self.all_groups()
            .flat_map(|g| &g.measurements)
            .filter(|m| m.visible)
            .map(|m| m.id)
            .collect()
    }

    /// Averages the shown measurements as the averaging says, in the background.
    fn run_averaging(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(averaging) = &self.averaging else {
            return;
        };
        if averaging.busy {
            return;
        }
        let (method, target) = (averaging.method, averaging.target);
        let name = averaging.name.read(cx).value().trim().to_string();
        let ids = self.shown_ids();
        let chosen = self.measurements_of(&ids);
        if chosen.len() < 2 {
            return;
        }
        // where all of them were measured
        let range = chosen
            .iter()
            .fold((0.0f64, f64::INFINITY), |(low, high), m| {
                (low.max(m.range.0), high.min(m.range.1))
            });
        if range.0 >= range.1 {
            notify_error(
                "The measurements share no frequency range.".into(),
                window,
                cx,
            );
            return;
        }
        let responses: Vec<Response> = chosen.iter().map(|m| m.response.clone()).collect();
        let mut about = vec![
            format!("{} of {} measurements", method.label(), chosen.len()),
            method.phase_note().to_string(),
        ];
        if method == Method::Vector {
            about.push(format!(
                "Peaks spread over {:.2} ms before aligning",
                average::peak_spread_ms(&responses)
            ));
        }
        about.extend(average::room_notes(&responses));
        about.extend(chosen.iter().map(|m| format!("– {}", m.full_name)));
        let how = Measured {
            at: Local::now(),
            about: about.into_iter().map(Into::into).collect(),
            range,
        };
        if let Some(averaging) = &mut self.averaging {
            averaging.busy = true;
        }
        cx.notify();
        let work = cx.background_spawn(async move { average::average(&responses, method) });
        cx.spawn_in(window, async move |this, cx| {
            let result = work.await;
            this.update_in(cx, |this, window, cx| match result {
                Ok(response) => this.add_average(response, target, &name, &how, window, cx),
                Err(error) => {
                    if let Some(averaging) = &mut this.averaging {
                        averaging.busy = false;
                    }
                    notify_error(error, window, cx);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    /// Puts the average `response` into the folder `target`, or a new one called `name`, and
    /// goes back to the list.
    fn add_average(
        &mut self,
        mut response: Response,
        target: Option<u64>,
        name: &str,
        how: &Measured,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match target.filter(|id| self.groups.iter().any(|g| g.id == *id)) {
            Some(id) => {
                let group = self.groups.iter().find(|g| g.id == id).expect("exists");
                // a name of its own in the folder: "Power average (RMS) 2"
                let taken: Vec<SharedString> =
                    group.measurements.iter().map(|m| m.name.clone()).collect();
                let free = |candidate: &str| !taken.iter().any(|t| same_name(t, candidate));
                if !free(&response.speaker) {
                    response.speaker = (2..)
                        .map(|n| format!("{} {n}", response.speaker))
                        .find(|candidate| free(candidate))
                        .expect("some number is free");
                }
                let folder = group.name.to_string();
                let m = self.new_measurement_of(response, &folder, how, None, "", window, cx);
                if let Some(group) = self.groups.iter_mut().find(|g| g.id == id) {
                    group.expanded = true;
                    group.measurements.push(m);
                }
            }
            None => {
                let name = if name.is_empty() {
                    let taken = self.group_names();
                    next_name("Average 1", taken.iter().map(|n| n.as_ref()))
                } else {
                    self.unique_group_name(name)
                };
                self.add_group(
                    name,
                    how.range,
                    how.about.iter().map(ToString::to_string).collect(),
                    how.at,
                    "",
                    vec![response],
                    window,
                    cx,
                );
                let taken = self.group_names();
                self.setup.update(cx, |setup, cx| {
                    setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
                });
            }
        }
        self.close_averaging(cx);
        self.refresh_plots(cx);
    }

    /// Asks where to and exports `what` of the measurement `id`.
    fn export(&mut self, id: u64, what: Export, window: &mut Window, cx: &mut Context<Self>) {
        let Some(m) = self
            .all_groups()
            .flat_map(|g| &g.measurements)
            .find(|m| m.id == id)
        else {
            return;
        };
        let (response, title, range) = (m.response.clone(), m.full_name.to_string(), m.range);
        let name = format!("{}.{}", session::file_name(&title), what.extension());
        let chosen = cx.prompt_for_new_path(&self.dialog_dir(), Some(&name));
        cx.spawn_in(window, async move |this, cx| {
            let path = match chosen.await {
                Ok(Ok(Some(path))) => path,
                Ok(Err(error)) => {
                    this.update_in(cx, |_, window, cx| {
                        notify_error(format!("No file dialog: {error}"), window, cx)
                    })
                    .ok();
                    return;
                }
                _ => return,
            };
            let target = path.clone();
            let result = cx
                .background_spawn(async move {
                    match what {
                        Export::ImpulseResponse => {
                            session::export_impulse_response(&response, &target)
                        }
                        Export::FrequencyResponse => {
                            session::export_frequency_response(&response, &title, range, &target)
                        }
                        Export::RoomAcoustics => session::export_room_acoustics(&response, &target),
                    }
                })
                .await;
            this.update_in(cx, |_, window, cx| match result {
                Ok(()) => {
                    let file = path.file_name().unwrap_or_default().to_string_lossy();
                    window
                        .push_notification(Notification::success(format!("Exported “{file}”.")), cx)
                }
                Err(error) => notify_error(error, window, cx),
            })
            .ok();
        })
        .detach();
    }

    fn apply(&mut self, action: Action, window: &mut Window, cx: &mut Context<Self>) {
        match action {
            Action::DeleteGroup(id) => self.groups.retain(|group| group.id != id),
            Action::Delete(id) => {
                for group in &mut self.groups {
                    group.measurements.retain(|m| m.id != id);
                }
                self.groups.retain(|group| !group.measurements.is_empty());
            }
            Action::Solo(id) => {
                for m in self.all_groups_mut().flat_map(|g| &mut g.measurements) {
                    m.visible = m.id == id;
                }
            }
            Action::Move { id, to } => self.move_measurement(id, to, window, cx),
        }
        if matches!(
            action,
            Action::DeleteGroup(_) | Action::Delete(_) | Action::Move { .. }
        ) {
            // the deleted numbers are free again
            let taken = self.group_names();
            self.setup.update(cx, |setup, cx| {
                setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
            });
        }
        self.refresh_plots(cx);
    }

    /// Edits the name of the folder `id` in the list. Enter or clicking elsewhere keeps the
    /// new name, Escape the old one.
    fn start_rename(&mut self, id: u64, window: &mut Window, cx: &mut Context<Self>) {
        let Some(group) = self.groups.iter().find(|group| group.id == id) else {
            return;
        };
        let name = group.name.clone();
        let field = cx.new(|cx| InputState::new(window, cx).default_value(name));
        let subscription =
            cx.subscribe_in(&field, window, |this, _, event: &InputEvent, window, cx| {
                match event {
                    // a name another folder has can't be kept: Enter does nothing, leaving
                    // gives up
                    InputEvent::PressEnter { .. } if !this.rename_clashes(cx) => {
                        this.finish_rename(true, window, cx)
                    }
                    InputEvent::Blur => {
                        let keep = !this.rename_clashes(cx);
                        this.finish_rename(keep, window, cx);
                    }
                    // shows whether the name clashes
                    InputEvent::Change => cx.notify(),
                    _ => {}
                }
            });
        // once the menu it may come from has closed and given focus back
        let focus = field.clone();
        cx.defer_in(window, move |_, window, cx| {
            focus.update(cx, |field, cx| {
                field.focus(window, cx);
                field.select_all(window, cx);
            });
        });
        self.renaming = Some(Renaming {
            group: id,
            field,
            _subscription: subscription,
        });
        cx.notify();
    }

    /// Whether another folder has the name being typed.
    fn rename_clashes(&self, cx: &App) -> bool {
        let Some(renaming) = &self.renaming else {
            return false;
        };
        let name = renaming.field.read(cx).value();
        self.groups
            .iter()
            .any(|group| group.id != renaming.group && same_name(&group.name, &name))
    }

    /// Ends renaming, with the new name if `keep` and it isn't empty.
    fn finish_rename(&mut self, keep: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(renaming) = self.renaming.take() else {
            return;
        };
        let name = renaming.field.read(cx).value().trim().to_string();
        if keep
            && !name.is_empty()
            && let Some(group) = self.groups.iter_mut().find(|g| g.id == renaming.group)
        {
            group.name = name.clone().into();
            // the plots name each curve after its folder
            for m in &mut group.measurements {
                m.follow_response(&name);
            }
            // a number may have come free or been taken
            let taken = self.group_names();
            self.setup.update(cx, |setup, cx| {
                setup.renumber(taken.iter().map(|n| n.as_ref()), window, cx)
            });
            self.refresh_plots(cx);
        }
        cx.notify();
    }

    /// Moves the measurement `id` into the folder `to`, or into a new one. It keeps when and
    /// how it was measured. A folder it leaves empty is removed.
    fn move_measurement(
        &mut self,
        id: u64,
        to: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(from) = self
            .groups
            .iter()
            .position(|group| group.measurements.iter().any(|m| m.id == id))
        else {
            return;
        };
        if to == Some(self.groups[from].id) {
            return;
        }
        let dest = match to {
            Some(to) => match self.groups.iter().position(|group| group.id == to) {
                Some(dest) => dest,
                None => return,
            },
            None => {
                let taken = self.group_names();
                let name = next_name("Folder 1", taken.iter().map(|n| n.as_ref()));
                self.groups.push(Group {
                    id: self.next_group_id,
                    name: name.into(),
                    notes: Notes::new("", window, cx),
                    expanded: true,
                    measurements: Vec::new(),
                });
                self.next_group_id += 1;
                self.groups.len() - 1
            }
        };
        let source = &mut self.groups[from].measurements;
        let at = source.iter().position(|m| m.id == id).expect("found above");
        let mut m = source.remove(at);
        let dest = &mut self.groups[dest];
        m.follow_response(&dest.name);
        dest.measurements.push(m);
        dest.expanded = true;
        self.groups.retain(|group| !group.measurements.is_empty());
    }

    /// Asks before deleting a measurement or a folder, then deletes it.
    fn confirm_delete(&self, action: Action, window: &mut Window, cx: &mut Context<Self>) {
        let (title, description) = match action {
            Action::DeleteGroup(id) => {
                let Some(group) = self.groups.iter().find(|g| g.id == id) else {
                    return;
                };
                let count = group.measurements.len();
                (
                    format!("Delete “{}”?", group.name),
                    format!(
                        "Its {count} measurement{} will be deleted. This can't be undone.",
                        if count == 1 { "" } else { "s" }
                    ),
                )
            }
            Action::Delete(id) => {
                let Some(m) = self
                    .groups
                    .iter()
                    .flat_map(|g| &g.measurements)
                    .find(|m| m.id == id)
                else {
                    return;
                };
                (
                    format!("Delete “{}”?", m.full_name),
                    "This can't be undone.".to_string(),
                )
            }
            Action::Solo(_) | Action::Move { .. } => return,
        };
        let app = cx.entity();
        window.open_alert_dialog(cx, move |alert, _, _| {
            let app = app.clone();
            alert
                .title(title.clone())
                .description(description.clone())
                .confirm()
                .ok_text("Delete")
                .ok_variant(ButtonVariant::Danger)
                .on_ok(move |_, window, cx| {
                    app.update(cx, |this, cx| this.apply(action, window, cx));
                    true
                })
        });
    }

    /// Highlights the measurements `ids` in the plots while the mouse is over their row,
    /// and stops when it leaves, unless it went on to another row meanwhile.
    fn hover_measurements(&mut self, ids: Rc<[u64]>, hovered: bool, cx: &mut Context<Self>) {
        let highlight: Rc<[u64]> = if hovered {
            ids
        } else if self.highlight == ids {
            Rc::new([])
        } else {
            return;
        };
        self.highlight = highlight.clone();
        for plot in [
            &self.magnitude,
            &self.phase,
            &self.group_delay,
            &self.impulse,
            &self.room,
        ] {
            plot.update(cx, |plot, cx| plot.set_highlight(highlight.clone(), cx));
        }
        // hidden ones among them are shown while the mouse is over them
        let hidden = self
            .all_groups()
            .flat_map(|g| &g.measurements)
            .any(|m| !m.visible);
        if hidden {
            self.refresh_plots(cx);
        }
    }

    /// Shows `tab` in its pane.
    fn set_tab(&mut self, tab: Tab, cx: &mut Context<Self>) {
        self.panes.activate(tab);
        self.refresh_plots(cx);
    }

    /// Moves a dragged tab to `target`.
    fn drop_tab(&mut self, tab: Tab, target: Target<Tab>, cx: &mut Context<Self>) {
        self.content_drop = None;
        if self.panes.drop_tab(tab, target) {
            if matches!(target, Target::Split { .. }) {
                self.splits += 1;
            }
            self.refresh_plots(cx);
        }
        cx.notify();
    }

    /// Follows a tab dragged over the plot of the `pane`th pane, to show where it would go.
    fn drag_over_content(
        &mut self,
        pane: usize,
        event: &DragMoveEvent<DraggedTab>,
        cx: &mut Context<Self>,
    ) {
        let bounds = event.bounds;
        let position = event.event.position;
        let drop = if bounds.contains(&position) {
            let offset = position - bounds.origin;
            let side = Side::near(offset.x / bounds.size.width, offset.y / bounds.size.height);
            let tab = event.drag(cx).0;
            self.panes
                .content_target(tab, pane, side)
                .map(|target| ContentDrop { pane, target })
        } else if self.content_drop.is_some_and(|drop| drop.pane == pane) {
            None
        } else {
            // over another pane, which keeps track of itself
            return;
        };
        let changed = match (self.content_drop, drop) {
            (Some(a), Some(b)) => a.pane != b.pane || a.target != b.target,
            (a, b) => a.is_some() != b.is_some(),
        };
        if changed {
            self.content_drop = drop;
            cx.notify();
        }
    }

    /// Drops a tab onto the plot of the `pane`th pane.
    fn drop_on_content(&mut self, pane: usize, tab: Tab, cx: &mut Context<Self>) {
        match self.content_drop.take() {
            Some(drop) if drop.pane == pane => self.drop_tab(tab, drop.target, cx),
            _ => cx.notify(),
        }
    }

    /// Switches the side bar. Out of the setup, its check lets go of the device.
    fn show_side_bar(&mut self, side_bar: SideBar, cx: &mut Context<Self>) {
        if side_bar != SideBar::Setup {
            self.setup.update(cx, |setup, cx| setup.stop_check(cx));
        }
        self.side_bar = side_bar;
    }

    /// Starts the check of the setup, with the test sound on `output` if given, unless the
    /// device is in use.
    fn start_check(&mut self, output: Option<u16>, cx: &mut Context<Self>) {
        if self.job.is_some() {
            return;
        }
        let live = self.live.is_some();
        self.setup.update(cx, |setup, cx| {
            if live {
                setup.set_error(Some("Stop the live measurement first.".into()), cx);
            } else {
                setup.start_check(output, cx);
            }
        });
    }

    fn new_measurement(&mut self, cx: &mut Context<Self>) {
        self.close_averaging(cx);
        self.show_side_bar(SideBar::Setup, cx);
        cx.notify();
    }

    /// Hands the visible measurements to the plots on show, computing the curves for the
    /// current smoothing where needed.
    fn refresh_plots(&mut self, cx: &mut Context<Self>) {
        let tabs: Vec<Tab> = self.panes.visible().collect();
        for tab in tabs {
            self.refresh_plot(tab, cx);
        }
        cx.notify();
    }

    fn refresh_plot(&mut self, tab: Tab, cx: &mut Context<Self>) {
        let room_parameter = self.room_parameter;
        let smoothing = self.smoothing(tab);
        // the smoothings still in use, whose curves are kept
        let smoothings = self.smoothings();
        let min_coherence = self.min_coherence;
        let frequency = tab.is_frequency();
        let mut range = (f64::INFINITY, 0.0f64);
        let mut traces = Vec::new();
        // the live curves last, so on top
        let highlight = self.highlight.clone();
        let groups: Vec<&mut Group> = self.all_groups_mut().collect();
        for group in groups.into_iter().rev() {
            // hidden ones under the mouse in the list are shown too, without fitting to them
            let shown = |m: &&mut Measurement| m.visible || highlight.contains(&m.id);
            for m in group.measurements.iter_mut().filter(shown) {
                // power and dB averages have a magnitude only
                if tab.needs_phase() && !m.response.origin.has_phase() {
                    continue;
                }
                let preview = !m.visible;
                if !preview {
                    range = (range.0.min(m.range.0), range.1.max(m.range.1));
                }
                let series = if tab == Tab::Room {
                    // only sweep measurements have room acoustics
                    let Some(acoustics) = &m.response.room else {
                        continue;
                    };
                    Series::Points(Rc::new(room_parameter.points(acoustics)))
                } else if frequency {
                    m.curves.retain(|c| smoothings.contains(&c.smoothing));
                    let curves = match m.curves.iter().find(|c| c.smoothing == smoothing) {
                        Some(curves) => curves.clone(),
                        None => {
                            let curves = Rc::new(Curves::new(
                                &m.response.frequency_response,
                                m.response.coherence.as_ref(),
                                m.range,
                                smoothing,
                            ));
                            m.curves.push(curves.clone());
                            curves
                        }
                    };
                    Series::Frequency(curves)
                } else {
                    Series::Points(m.impulse.clone())
                };
                traces.push(Trace {
                    id: m.id,
                    name: m.full_name.clone(),
                    color: m.preview_color.unwrap_or(m.color),
                    series,
                    min_coherence,
                    preview,
                });
            }
        }
        if !range.0.is_finite() {
            range = (20.0, 20_000.0);
        }
        if tab == Tab::Room {
            // the octave bands, with half an octave to spare
            let (low, high) = (room::BANDS[0], room::BANDS[room::BANDS.len() - 1]);
            range = (low / 2f64.sqrt(), high * 2f64.sqrt());
        }
        self.plot(tab).update(cx, |plot, cx| {
            plot.set_traces(traces, range, cx);
            if tab == Tab::Room {
                plot.set_kind(PlotKind::Room(room_parameter), cx);
            }
        });
    }

    fn plot(&self, tab: Tab) -> &Entity<Plot> {
        match tab {
            Tab::Magnitude => &self.magnitude,
            Tab::Phase => &self.phase,
            Tab::GroupDelay => &self.group_delay,
            Tab::Impulse => &self.impulse,
            Tab::Room => &self.room,
        }
    }

    fn render_title_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        TitleBar::new().child(
            h_flex().w_full().pr_2().justify_between().child(
                h_flex()
                    .gap_2()
                    .child(
                        Icon::new(gpui_kit::assets::IconName::AudioWaveform)
                            .small()
                            .text_color(palette::accent(cx)),
                    )
                    .child(div().text_sm().child("audio-lab"))
                    .child(
                        div()
                            .text_sm()
                            .text_color(palette::text_muted(cx))
                            .child(self.session_name().unwrap_or_else(|| "Measurements".into())),
                    ),
            ),
        )
    }

    fn render_side_bar(&self, cx: &mut Context<Self>) -> AnyElement {
        if let Some(job) = &self.job {
            return self.render_progress(job, cx).into_any_element();
        }
        match self.side_bar {
            SideBar::Setup => self.setup.clone().into_any_element(),
            SideBar::Measurements => self.render_list(cx).into_any_element(),
            SideBar::Average => self.render_averaging(cx).into_any_element(),
        }
    }

    /// Stops the sweep that runs. What it measured so far is thrown away.
    fn stop_job(&mut self, cx: &mut Context<Self>) {
        if let Some(job) = &self.job {
            job.stop();
        }
        cx.notify();
    }

    /// While a sweep runs: how far along it is, and a button to stop it. Laid out like the
    /// setup, so Stop is where Start was: under the mouse, in case it was started by accident.
    fn render_progress(&self, job: &Job, cx: &mut Context<Self>) -> impl IntoElement {
        let remaining = job.remaining().as_secs();
        let stopping = job.is_stopped();
        // large, above the progress bar; the time under a small label
        let (label, status) = if stopping {
            (None, "Stopping…".to_string())
        } else if remaining > 0 {
            (
                Some("Time left"),
                format!("{}:{:02}", remaining / 60, remaining % 60),
            )
        } else {
            (None, "Analyzing…".to_string())
        };
        // under Start was a line, except for the simulated device: one under Stop too, so it
        // is exactly where Start was
        let line_below = !job.request.is_simulated();
        v_flex()
            .size_full()
            .child(panel_header("Measuring", cx))
            .child(
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .p_3()
                    .gap_3()
                    .child(
                        v_flex()
                            .when_some(label, |this, label| {
                                this.child(
                                    div()
                                        .text_xs()
                                        .text_color(palette::text_muted(cx))
                                        .child(label),
                                )
                            })
                            .child(div().text_3xl().font_semibold().child(status)),
                    )
                    .child(Progress::new("measure-progress").value(job.progress() * 100.0)),
            )
            .child(
                v_flex()
                    .flex_shrink_0()
                    .p_3()
                    .gap_2()
                    .border_t_1()
                    .border_color(palette::border(cx))
                    .child(
                        Button::new("measure-stop")
                            .danger()
                            .small()
                            .w_full()
                            .icon(IconName::Square)
                            .label("Stop measurement")
                            .disabled(stopping)
                            .on_click(cx.listener(|this, _, _, cx| this.stop_job(cx))),
                    )
                    .when(line_below, |this| this.child(hint(cx, "Keep it quiet."))),
            )
    }

    /// The folders and their measurements: live on top, then the newest.
    fn render_rows(&self, cx: &mut Context<Self>) -> Div {
        let mut list = v_flex().w_full().py_1();
        let live = self.live.iter().map(|run| &run.group);
        for group in live.chain(self.groups.iter().rev()) {
            list = list.child(self.render_group_row(group, cx));
            if group.expanded {
                for m in &group.measurements {
                    list = list.child(self.render_measurement_row(m, group.id == LIVE_GROUP, cx));
                }
            }
        }
        list
    }

    /// The averaging in the side bar: the list, where the shown measurements are those
    /// averaged, and below it how to average them and where to put the result.
    fn render_averaging(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(averaging) = &self.averaging else {
            return div();
        };
        let shown = self.num_visible();
        let enough = shown >= 2;
        // a vector average is for repeats at one position: say if these don't look like it
        let concerns = if averaging.method == Method::Vector && enough {
            let responses: Vec<Response> = self
                .measurements_of(&self.shown_ids())
                .iter()
                .map(|m| m.response.clone())
                .collect();
            average::vector_concerns(&responses)
        } else {
            Vec::new()
        };
        let label = |text: &'static str, cx: &App| {
            div()
                .text_xs()
                .font_medium()
                .text_color(palette::text_muted(cx))
                .child(text)
        };
        let target_name: SharedString = averaging
            .target
            .and_then(|id| self.groups.iter().find(|g| g.id == id))
            .map_or("New folder".into(), |g| g.name.clone());
        // where the average can go: a new folder, or one of the others, newest first
        let folders: Vec<(u64, SharedString)> = self
            .groups
            .iter()
            .rev()
            .map(|g| (g.id, g.name.clone()))
            .collect();
        let target = averaging.target;
        let app = cx.entity().downgrade();
        let methods: Vec<Div> = Method::ALL
            .into_iter()
            .enumerate()
            .map(|(ix, method)| {
                h_flex()
                    .gap_1()
                    .child(
                        Radio::new(("average-method", ix))
                            .label(method.label())
                            .checked(averaging.method == method)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(averaging) = &mut this.averaging {
                                    averaging.method = method;
                                }
                                cx.notify();
                            })),
                    )
                    .child(explainer(
                        ("average-method-info", ix),
                        method.label(),
                        "What it does",
                        method.description(),
                        method.when_to_use(),
                        cx,
                    ))
            })
            .collect();
        div().size_full().child(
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
                            Button::new("average-back")
                                .ghost()
                                .xsmall()
                                .icon(IconName::ArrowLeft)
                                .tooltip("Back to the measurements")
                                .on_click(cx.listener(|this, _, _, cx| this.close_averaging(cx))),
                        )
                        .child(div().text_sm().font_medium().child("Average measurements")),
                )
                .child(
                    div()
                        .px_3()
                        .py_2()
                        .text_xs()
                        .text_color(palette::text_muted(cx))
                        .border_b_1()
                        .border_color(palette::border(cx))
                        .child("Tick the measurements to average: those shown are averaged."),
                )
                .child(
                    div().flex_1().min_h_0().child(
                        v_flex()
                            .id("average-list")
                            .size_full()
                            .overflow_y_scrollbar()
                            .child(self.render_rows(cx)),
                    ),
                )
                .child(
                    v_flex()
                        .flex_shrink_0()
                        .p_3()
                        .gap_3()
                        .border_t_1()
                        .border_color(palette::border(cx))
                        .child(
                            div()
                                .text_xs()
                                .text_color(if enough {
                                    palette::text_muted(cx)
                                } else {
                                    palette::error(cx)
                                })
                                .child(if enough {
                                    format!("{shown} measurements are averaged.")
                                } else {
                                    "Show at least two measurements to average them.".into()
                                }),
                        )
                        .child(
                            v_flex()
                                .w_full()
                                .gap_1()
                                .child(label("Method", cx))
                                .children(methods)
                                .when(!concerns.is_empty(), |this| {
                                    this.child(vector_warning(&concerns, cx))
                                }),
                        )
                        .child(
                            v_flex()
                                .gap_1()
                                .child(label("Put the average in", cx))
                                .child(
                                    Button::new("average-target")
                                        .outline()
                                        .small()
                                        .w_full()
                                        .icon(IconName::Folder)
                                        .label(target_name)
                                        .dropdown_menu(move |mut menu, _, _| {
                                            let pick = |to: Option<u64>| {
                                                let app = app.clone();
                                                move |_: &ClickEvent,
                                                      _: &mut Window,
                                                      cx: &mut App| {
                                                    app.update(cx, |this, cx| {
                                                        if let Some(averaging) =
                                                            &mut this.averaging
                                                        {
                                                            averaging.target = to;
                                                        }
                                                        cx.notify();
                                                    })
                                                    .ok();
                                                }
                                            };
                                            menu = menu.item(
                                                PopupMenuItem::new("New folder")
                                                    .icon(gpui_kit::assets::IconName::FolderPlus)
                                                    .checked(target.is_none())
                                                    .on_click(pick(None)),
                                            );
                                            if !folders.is_empty() {
                                                menu = menu.separator();
                                            }
                                            for (id, name) in &folders {
                                                menu = menu.item(
                                                    PopupMenuItem::new(name.clone())
                                                        .checked(target == Some(*id))
                                                        .on_click(pick(Some(*id))),
                                                );
                                            }
                                            menu
                                        }),
                                )
                                .when(averaging.target.is_none(), |this| {
                                    this.child(Input::new(&averaging.name).small())
                                }),
                        )
                        .child(
                            h_flex()
                                .gap_2()
                                .child(
                                    Button::new("average-cancel")
                                        .flex_1()
                                        .label("Cancel")
                                        .on_click(
                                            cx.listener(|this, _, _, cx| this.close_averaging(cx)),
                                        ),
                                )
                                .child(
                                    Button::new("average-run")
                                        .flex_1()
                                        .primary()
                                        .label(if averaging.busy {
                                            "Averaging…"
                                        } else {
                                            "Average"
                                        })
                                        .disabled(!enough || averaging.busy)
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.run_averaging(window, cx)
                                        })),
                                ),
                        ),
                ),
        )
    }

    fn render_list(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let list = self.render_rows(cx);
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .h(px(36.0))
                    .flex_shrink_0()
                    .pl_3()
                    .pr_2()
                    .justify_between()
                    .border_b_1()
                    .border_color(palette::border(cx))
                    .child(
                        div()
                            .text_xs()
                            .font_medium()
                            .text_color(palette::text_muted(cx))
                            .child("MEASUREMENTS"),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .child(
                                Button::new("new")
                                    .ghost()
                                    .xsmall()
                                    .icon(IconName::Plus)
                                    .tooltip("New measurement (Ctrl+N)")
                                    .on_click(
                                        cx.listener(|this, _, _, cx| this.new_measurement(cx)),
                                    ),
                            )
                            .child(
                                Button::new("average")
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(gpui_kit::assets::IconName::Sigma))
                                    .tooltip("Average measurements")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.open_averaging(window, cx)
                                    })),
                            )
                            .child(self.render_session_menu()),
                    ),
            )
            .when_some(self.live.as_ref(), |this, run| {
                this.child(self.render_live(run, cx))
            })
            .when(!self.warnings.is_empty(), |this| {
                this.child(self.render_warnings(cx))
            })
            .child(
                div().flex_1().min_h_0().child(
                    v_flex()
                        .id("measurement-list")
                        .size_full()
                        .overflow_y_scrollbar()
                        .map(|this| {
                            if self.groups.is_empty() && self.live.is_none() {
                                this.child(
                                    v_flex()
                                        .p_4()
                                        .gap_3()
                                        .items_center()
                                        .child(
                                            div()
                                                .text_sm()
                                                .text_color(palette::text_placeholder(cx))
                                                .child("No measurements yet."),
                                        )
                                        .child(
                                            Button::new("first")
                                                .small()
                                                .icon(IconName::Plus)
                                                .label("New measurement")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.new_measurement(cx)
                                                })),
                                        )
                                        .child(
                                            Button::new("open-first")
                                                .small()
                                                .ghost()
                                                .icon(gpui_kit::assets::IconName::FolderOpen)
                                                .label("Open session…")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.open_session(window, cx)
                                                })),
                                        ),
                                )
                            } else {
                                this.child(list)
                            }
                        }),
                ),
            )
    }

    /// The menu next to the list's title: saving and opening sessions, importing.
    fn render_session_menu(&self) -> impl IntoElement {
        let focus = self.focus_handle.clone();
        Button::new("session-menu")
            .ghost()
            .xsmall()
            .icon(Icon::new(gpui_kit::assets::IconName::EllipsisVertical))
            .tooltip("Session")
            .dropdown_menu_with_anchor(gpui::Anchor::TopRight, move |menu, _, _| {
                use gpui_kit::assets::IconName as Icons;
                menu.action_context(focus.clone())
                    .menu_with_icon("Open session…", Icons::FolderOpen, Box::new(OpenSession))
                    .menu_with_icon("Save session", Icons::Save, Box::new(SaveSession))
                    .menu_with_icon("Save session as…", Icons::SavePen, Box::new(SaveSessionAs))
                    .separator()
                    .menu_with_icon(
                        "Import impulse responses…",
                        Icons::Import,
                        Box::new(ImportImpulseResponses),
                    )
            })
    }

    /// The controls of a running live measurement: which speakers play, the level, the
    /// levels the mics hear, and a snapshot.
    fn render_live(&self, run: &LiveRun, cx: &mut Context<Self>) -> impl IntoElement {
        let live = &run.live;
        let level = run.level.read(cx).value().start();
        let delays = live.delays_ms.as_ref();
        v_flex()
            .m_2()
            .p_2()
            .gap_2()
            .rounded(px(4.0))
            .border_1()
            .border_color(palette::accent(cx).opacity(0.4))
            .bg(palette::accent(cx).opacity(0.06))
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        Icon::new(gpui_kit::assets::IconName::Radio)
                            .small()
                            .text_color(palette::accent(cx)),
                    )
                    .child(div().flex_1().text_sm().font_medium().child("Live"))
                    .child(
                        Button::new("live-stop")
                            .ghost()
                            .xsmall()
                            .icon(IconName::Square)
                            .label("Stop")
                            .on_click(cx.listener(|this, _, _, cx| this.stop_live(cx))),
                    ),
            )
            // which speakers play
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .text_color(palette::text_muted(cx))
                            .child("Plays on"),
                    )
                    .children(live.request.speakers.iter().enumerate().map(
                        |(index, (_, name))| {
                            Checkbox::new(("live-speaker", index))
                                .small()
                                .label(name.clone())
                                .checked(live.is_playing(index))
                                .on_change(cx.listener(move |this, checked: &bool, _, cx| {
                                    if let Some(run) = &mut this.live {
                                        run.live.set_playing(index, *checked);
                                    }
                                    cx.notify();
                                }))
                        },
                    )),
            )
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(palette::text_muted(cx))
                            .child("Level"),
                    )
                    .child(div().flex_1().child(Slider::new(&run.level)))
                    .child(
                        div()
                            .w(px(64.0))
                            .text_xs()
                            .text_color(palette::text_muted(cx))
                            .child(format!("{level:.0} dBFS")),
                    ),
            )
            // what the mics hear
            .children(run.group.measurements.iter().enumerate().map(|(index, m)| {
                let peak = m.response.peak_db.unwrap_or(f64::NEG_INFINITY);
                let clipping = m.response.clips();
                // when the sound arrives after the loopback, or else the delay found
                let response = &m.response;
                let delay = match response.latency {
                    Some(_) => Some(
                        (response.start_time() + response.peak())
                            / response.impulse_response.sample_rate()
                            * 1000.0,
                    ),
                    None => delays.and_then(|delays| delays.get(index)).copied(),
                };
                h_flex()
                    .gap_2()
                    .text_xs()
                    .text_color(if clipping {
                        palette::error(cx)
                    } else {
                        palette::text_muted(cx)
                    })
                    .child(div().flex_1().child(m.response.mic.clone()))
                    .when_some(delay, |this, delay| this.child(format!("{delay:.2} ms")))
                    .child(if clipping {
                        "clipping!".to_string()
                    } else {
                        format!("peak {peak:.1} dBFS")
                    })
            }))
            .when_some(live.loopback, |this, loopback| {
                let (text, problem) = match loopback.latency {
                    _ if loopback.clips => ("clipping!".to_string(), true),
                    Some(latency) => {
                        let ms = latency as f64 / live.request.sample_rate * 1000.0;
                        (format!("latency {ms:.2} ms"), false)
                    }
                    None => ("no signal".to_string(), true),
                };
                this.child(
                    h_flex()
                        .gap_2()
                        .text_xs()
                        .text_color(if problem {
                            palette::warning(cx)
                        } else {
                            palette::text_muted(cx)
                        })
                        .child(div().flex_1().child("Loopback"))
                        .child(text),
                )
            })
            .when(
                run.status.dropouts > 0 || run.status.lost_frames > 0,
                |this| {
                    this.child(
                        div()
                            .text_xs()
                            .text_color(palette::warning(cx))
                            .child(format!(
                                "Dropouts: {} · lost frames: {}",
                                run.status.dropouts, run.status.lost_frames
                            )),
                    )
                },
            )
            .when_some(run.error.clone(), |this, error| {
                this.child(div().text_xs().text_color(palette::error(cx)).child(error))
            })
            // what is going on now; snapshots keep it
            .child(notes_field(&run.group.notes.field, cx))
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        Button::new("live-snapshot")
                            .primary()
                            .xsmall()
                            .icon(gpui_kit::assets::IconName::Camera)
                            .label("Snapshot")
                            .tooltip("Keep the live curves as they are now, in a folder")
                            .disabled(run.group.measurements.is_empty())
                            .on_click(cx.listener(|this, _, window, cx| this.snapshot(window, cx))),
                    )
                    .child(
                        Button::new("live-find-delays")
                            .ghost()
                            .xsmall()
                            .icon(gpui_kit::assets::IconName::Crosshair)
                            .label("Find delays")
                            // the phase counts from the loopback instead
                            .disabled(
                                live.request.travel_ms.is_some()
                                    && live.loopback.is_some_and(|l| l.latency.is_some()),
                            )
                            .tooltip(
                                "Take each mic's delay from the peak of its impulse response \
                                 and keep it, so changes show in the phase",
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(run) = &mut this.live {
                                    run.live.find_delays();
                                }
                                cx.notify();
                            })),
                    ),
            )
    }

    fn render_warnings(&self, cx: &mut Context<Self>) -> impl IntoElement {
        v_flex()
            .m_2()
            .p_2()
            .gap_1()
            .rounded(px(4.0))
            .border_1()
            .border_color(palette::warning(cx).opacity(0.4))
            .bg(palette::warning(cx).opacity(0.08))
            .children(self.warnings.iter().map(|warning| {
                h_flex()
                    .gap_2()
                    .items_start()
                    .child(
                        Icon::new(IconName::TriangleAlert)
                            .xsmall()
                            .text_color(palette::warning(cx)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .text_color(palette::text(cx))
                            .child(warning.clone()),
                    )
            }))
            .child(
                h_flex().justify_end().child(
                    Button::new("dismiss")
                        .ghost()
                        .xsmall()
                        .label("Dismiss")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.warnings.clear();
                            cx.notify();
                        })),
                ),
            )
    }

    fn render_group_row(&self, group: &Group, cx: &mut Context<Self>) -> impl IntoElement {
        let id = group.id;
        let app = cx.entity();
        let all = group.measurements.iter().all(|m| m.visible);
        let some = group.measurements.iter().any(|m| m.visible);
        let row_group = SharedString::from(format!("group-row-{id}"));
        let ids: Rc<[u64]> = group.measurements.iter().map(|m| m.id).collect();
        h_flex()
            .id(("group", id))
            .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                this.hover_measurements(ids.clone(), *hovered, cx)
            }))
            .group(row_group.clone())
            .h(px(26.0))
            .pl_2()
            .pr_1()
            .gap_1p5()
            .w_full()
            .cursor_pointer()
            .hover(|style| style.bg(palette::hover(cx)))
            .on_click(cx.listener(move |this, _, _, cx| {
                if let Some(group) = this.all_groups_mut().find(|g| g.id == id) {
                    group.expanded = !group.expanded;
                }
                cx.notify();
            }))
            .child(
                Icon::new(if group.expanded {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .xsmall()
                .text_color(palette::text_muted(cx)),
            )
            .child(if id == LIVE_GROUP {
                Icon::new(gpui_kit::assets::IconName::Radio)
                    .small()
                    .text_color(palette::accent(cx))
            } else {
                Icon::new(if group.expanded {
                    IconName::FolderOpen
                } else {
                    IconName::Folder
                })
                .small()
                .text_color(palette::text_muted(cx))
            })
            .map(
                |this| match self.renaming.as_ref().filter(|r| r.group == id) {
                    Some(renaming) => this
                        .child(
                            div()
                                .id(("rename", id))
                                .flex_1()
                                .min_w_0()
                                // typing and clicking in the field don't open or close the folder
                                .on_click(|_, _, cx| cx.stop_propagation())
                                .capture_key_down(cx.listener(
                                    |this, event: &KeyDownEvent, window, cx| {
                                        if event.keystroke.key == "escape" {
                                            cx.stop_propagation();
                                            this.finish_rename(false, window, cx);
                                        }
                                    },
                                ))
                                .child(
                                    Input::new(&renaming.field).xsmall().when(
                                        self.rename_clashes(cx),
                                        |this| {
                                            this.focus_ring(false).border_color(palette::error(cx))
                                        },
                                    ),
                                ),
                        )
                        // why Enter does nothing
                        .when(self.rename_clashes(cx), |this| {
                            let name = renaming.field.read(cx).value();
                            this.child(name_clash(
                                ("rename-clash", id),
                                format!("There is a folder called “{}” already", name.trim()),
                                cx,
                            ))
                        }),
                    None => this.child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_ellipsis()
                            .text_sm()
                            .text_color(if some {
                                palette::text(cx)
                            } else {
                                palette::text_placeholder(cx)
                            })
                            .child(group.name.clone()),
                    ),
                },
            )
            .child(
                div()
                    .text_xs()
                    .text_color(palette::text_placeholder(cx))
                    .child(format!("{}", group.measurements.len())),
            )
            .child(trailing(
                info_button(
                    ("group-info", id),
                    Info {
                        title: group.name.clone(),
                        // live tells since when and how it measures; a folder what its
                        // measurements have in common
                        when: match &self.live {
                            Some(run) if id == LIVE_GROUP => when(run.how.at, true),
                            _ => span(group.measurements.iter().map(|m| m.measured)),
                        },
                        lines: match &self.live {
                            Some(run) if id == LIVE_GROUP => run.how.about.to_vec(),
                            _ => common_about(group.measurements.iter().map(|m| &m.about)),
                        },
                        notes: group.notes.field.clone(),
                        note_text: group.notes.text(cx),
                    },
                    cx,
                ),
                div()
                    .relative()
                    .child(
                        Checkbox::new(("group-visible", id))
                            .small()
                            .checked(all)
                            .when(some && !all, |this| this.tooltip("Some are shown"))
                            .when(!(some && !all), |this| this.tooltip("Show or hide all"))
                            .on_change(cx.listener(move |this, checked: &bool, _, cx| {
                                cx.stop_propagation();
                                if let Some(group) = this.all_groups_mut().find(|g| g.id == id) {
                                    group
                                        .measurements
                                        .iter_mut()
                                        .for_each(|m| m.visible = *checked);
                                }
                                this.refresh_plots(cx);
                            })),
                    )
                    // some shown: a dash over the box; clicking it still shows all
                    .when(some && !all, |this| this.child(partly_checked_mark(cx))),
            ))
            .context_menu(move |menu, _, _| {
                let app = app.clone();
                if id == LIVE_GROUP {
                    return menu.item(
                        PopupMenuItem::new("Stop live")
                            .icon(IconName::Square)
                            .on_click(move |_, _, cx| {
                                app.update(cx, |this, cx| this.stop_live(cx))
                            }),
                    );
                }
                let rename = app.clone();
                menu.item(
                    PopupMenuItem::new("Rename")
                        .icon(gpui_kit::assets::IconName::Pencil)
                        .on_click(move |_, window, cx| {
                            rename.update(cx, |this, cx| this.start_rename(id, window, cx))
                        }),
                )
                .separator()
                .item(
                    PopupMenuItem::new("Delete…")
                        .icon(IconName::Delete)
                        .on_click(move |_, window, cx| {
                            app.update(cx, |this, cx| {
                                this.confirm_delete(Action::DeleteGroup(id), window, cx)
                            })
                        }),
                )
            })
    }

    /// A measurement in the list; `live` ones change all the time and can't be deleted.
    fn render_measurement_row(
        &self,
        m: &Measurement,
        live: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let id = m.id;
        let details = details(&m.response);
        // where it can move: the other folders, newest first like the list
        let folders: Vec<(u64, SharedString)> = self
            .groups
            .iter()
            .rev()
            .filter(|group| group.measurements.iter().all(|other| other.id != id))
            .map(|group| (group.id, group.name.clone()))
            .collect();
        let app = cx.entity();
        let ids: Rc<[u64]> = Rc::new([id]);
        let has_room = m.response.room.is_some();
        let has_phase = m.response.origin.has_phase();
        h_flex()
            .id(("measurement", id))
            .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                this.hover_measurements(ids.clone(), *hovered, cx)
            }))
            .h(px(26.0))
            .pl(px(34.0))
            .pr_1()
            .gap_2()
            .w_full()
            .cursor_pointer()
            .hover(|style| style.bg(palette::hover(cx)))
            .on_click(cx.listener(move |this, _, _, cx| {
                if let Some(m) = this.measurement_mut(id) {
                    m.visible = !m.visible;
                }
                this.refresh_plots(cx);
            }))
            .child(
                div()
                    .id(("color", id))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(ColorPicker::new(&m.color_picker).xsmall()),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .text_sm()
                    .text_color(if m.visible {
                        palette::text(cx)
                    } else {
                        palette::text_placeholder(cx)
                    })
                    .child(m.name.clone()),
            )
            .when(m.response.clips(), |this| {
                this.child(
                    div()
                        .id(("clipping", id))
                        .flex_shrink_0()
                        .tooltip(|window, cx| {
                            gpui_kit::component::tooltip::Tooltip::new(
                                "The recording clips, lower the level or the input gain",
                            )
                            .build(window, cx)
                        })
                        .child(
                            Icon::new(IconName::TriangleAlert)
                                .xsmall()
                                .text_color(palette::warning(cx)),
                        ),
                )
            })
            .child(trailing(
                info_button(
                    ("measurement-info", id),
                    Info {
                        title: m.full_name.clone(),
                        when: when(m.measured, live),
                        lines: m.about.iter().chain(&details).cloned().collect(),
                        notes: m.notes.field.clone(),
                        note_text: m.notes.text(cx),
                    },
                    cx,
                ),
                Checkbox::new(("visible", id))
                    .small()
                    .checked(m.visible)
                    .on_change(cx.listener(move |this, checked: &bool, _, cx| {
                        cx.stop_propagation();
                        if let Some(m) = this.measurement_mut(id) {
                            m.visible = *checked;
                        }
                        this.refresh_plots(cx);
                    })),
            ))
            .context_menu(move |mut menu, window, cx| {
                let solo = app.clone();
                let delete = app.clone();
                for line in &details {
                    menu = menu.label(line.clone());
                }
                let exporter = app.clone();
                menu = menu
                    .separator()
                    .item(
                        PopupMenuItem::new("Show only this").on_click(move |_, window, cx| {
                            solo.update(cx, |this, cx| this.apply(Action::Solo(id), window, cx));
                        }),
                    )
                    .submenu_with_icon(
                        Some(gpui_kit::assets::IconName::FileOutput.into()),
                        "Export",
                        window,
                        cx,
                        move |mut menu, _, _| {
                            let mut kinds = Vec::new();
                            // power and dB averages have no impulse response of their own
                            if has_phase {
                                kinds.push(("Impulse response (WAV)…", Export::ImpulseResponse));
                            }
                            kinds.push(("Frequency response (FRD)…", Export::FrequencyResponse));
                            if has_room {
                                kinds.push(("Room acoustics (CSV)…", Export::RoomAcoustics));
                            }
                            for (label, what) in kinds {
                                let exporter = exporter.clone();
                                menu = menu.item(PopupMenuItem::new(label).on_click(
                                    move |_, window, cx| {
                                        exporter.update(cx, |this, cx| {
                                            this.export(id, what, window, cx)
                                        });
                                    },
                                ));
                            }
                            menu
                        },
                    );
                if live {
                    return menu;
                }
                let folders = folders.clone();
                let mover = app.clone();
                menu = menu.separator().submenu_with_icon(
                    Some(gpui_kit::assets::IconName::FolderInput.into()),
                    "Move to",
                    window,
                    cx,
                    move |mut menu, _, _| {
                        for (folder, name) in &folders {
                            let (mover, to) = (mover.clone(), *folder);
                            menu = menu.item(
                                PopupMenuItem::new(name.clone())
                                    .icon(IconName::Folder)
                                    .on_click(move |_, window, cx| {
                                        mover.update(cx, |this, cx| {
                                            this.apply(
                                                Action::Move { id, to: Some(to) },
                                                window,
                                                cx,
                                            )
                                        });
                                    }),
                            );
                        }
                        if !folders.is_empty() {
                            menu = menu.separator();
                        }
                        let mover = mover.clone();
                        menu.item(
                            PopupMenuItem::new("New folder")
                                .icon(gpui_kit::assets::IconName::FolderPlus)
                                .on_click(move |_, window, cx| {
                                    mover.update(cx, |this, cx| {
                                        this.apply(Action::Move { id, to: None }, window, cx)
                                    });
                                }),
                        )
                    },
                );
                menu.separator()
                    .item(
                        PopupMenuItem::new("Delete…").on_click(move |_, window, cx| {
                            delete.update(cx, |this, cx| {
                                this.confirm_delete(Action::Delete(id), window, cx)
                            });
                        }),
                    )
            })
    }

    /// The tabs of the `ix`th pane. They can be dragged to reorder them, to the other pane,
    /// or onto a plot to split the view.
    fn render_tab_bar(&self, ix: usize, cx: &mut Context<Self>) -> impl IntoElement {
        let pane = &self.panes.panes[ix];
        h_flex()
            .h(px(34.0))
            .flex_shrink_0()
            .bg(palette::tab_bar(cx))
            .border_b_1()
            .border_color(palette::border(cx))
            .children(pane.tabs.iter().map(|&tab| {
                let active = tab == pane.active;
                let group = SharedString::from(format!("tab-{ix}-{}", tab.title()));
                h_flex()
                    .id(tab.title())
                    .group(group.clone())
                    .relative()
                    .h_full()
                    .px_4()
                    .border_r_1()
                    .border_color(palette::border(cx))
                    .text_sm()
                    .cursor_pointer()
                    .map(|this| {
                        if active {
                            // the active tab is part of the plot below it
                            this.bg(palette::tab_active(cx))
                                .text_color(palette::text(cx))
                                .mb(px(-1.0))
                                .h(px(35.0))
                        } else {
                            this.text_color(palette::text_muted(cx))
                                .hover(|style| style.bg(palette::hover(cx)))
                        }
                    })
                    .on_click(cx.listener(move |this, _, _, cx| this.set_tab(tab, cx)))
                    .on_drag(DraggedTab(tab), |dragged, _, _, cx| {
                        let title = dragged.0.title();
                        cx.new(|_| TabGhost(title))
                    })
                    .on_drop(cx.listener(move |this, dragged: &DraggedTab, _, cx| {
                        let target = Target::Tabs {
                            pane: ix,
                            before: Some(tab),
                        };
                        this.drop_tab(dragged.0, target, cx)
                    }))
                    .child(tab.title())
                    .child(drop_line(group, cx))
            }))
            // the free space after the tabs: drops there go last
            .child(
                div()
                    .id(("tab-bar-end", ix))
                    .group(SharedString::from(format!("tab-bar-end-{ix}")))
                    .relative()
                    .flex_1()
                    .h_full()
                    .child(drop_line(format!("tab-bar-end-{ix}").into(), cx))
                    .on_drop(cx.listener(move |this, dragged: &DraggedTab, _, cx| {
                        let target = Target::Tabs {
                            pane: ix,
                            before: None,
                        };
                        this.drop_tab(dragged.0, target, cx)
                    })),
            )
    }

    /// The panes: one, or two split side by side or one above the other.
    fn render_panes(&self, cx: &mut Context<Self>) -> AnyElement {
        if !self.panes.is_split() {
            return self.render_pane(0, cx).into_any_element();
        }
        let id = SharedString::from(format!("panes-{}", self.splits));
        let group = if self.panes.stacked {
            v_resizable(id)
        } else {
            h_resizable(id)
        };
        (0..self.panes.panes.len())
            .fold(group, |group, ix| {
                group.child(resizable_panel().child(self.render_pane(ix, cx)))
            })
            .into_any_element()
    }

    /// The `ix`th pane: its tabs and the plot of the active one.
    fn render_pane(&self, ix: usize, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = self.panes.panes[ix].active;
        let drop = self
            .content_drop
            .filter(|drop| drop.pane == ix && cx.has_active_drag());
        v_flex()
            .size_full()
            .child(self.render_tab_bar(ix, cx))
            .children(self.render_toolbar(tab, ix, cx))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .on_drag_move(
                        cx.listener(move |this, event, _, cx| {
                            this.drag_over_content(ix, event, cx)
                        }),
                    )
                    .on_drop(cx.listener(move |this, dragged: &DraggedTab, _, cx| {
                        this.drop_on_content(ix, dragged.0, cx)
                    }))
                    .child(self.render_plot(tab, ix, cx))
                    .when_some(drop, |this, drop| this.child(drop_overlay(drop.target, cx))),
            )
    }

    /// The settings for `tab`, shown in the `pane`th pane under its tab bar, or `None` if the
    /// tab has none.
    fn render_toolbar(&self, tab: Tab, pane: usize, cx: &mut Context<Self>) -> Option<Div> {
        let toolbar = h_flex()
            .h(px(36.0))
            .flex_shrink_0()
            .px_3()
            .gap_3()
            .bg(palette::editor(cx))
            .border_b_1()
            .border_color(palette::border(cx));
        if tab == Tab::Room {
            return Some(toolbar.child(self.render_room_parameters(cx)).child(
                // at the right end, like the other plots'
                div().ml_auto().child(self.render_room_parameter_info(cx)),
            ));
        }
        // what the plot shows, at the right end
        let info = || {
            div().ml_auto().child(explainer(
                tab.info_id(),
                tab.title(),
                "What it shows",
                tab.description(),
                tab.when_to_use(),
                cx,
            ))
        };
        let Some(plot) = tab.frequency_index() else {
            return Some(toolbar.child(info()));
        };
        let smoothing = self.smoothing[plot];
        // only live measurements and their snapshots know their coherence
        let coherence = self
            .all_groups()
            .flat_map(|g| &g.measurements)
            .any(|m| m.visible && m.response.coherence.is_some());
        let toolbar = toolbar
            .child(
                h_flex()
                    .gap_3()
                    .child(
                        Checkbox::new(("smoothing", pane))
                            .small()
                            .label("Smoothing")
                            .checked(smoothing.enabled)
                            .on_change(cx.listener(move |this, checked: &bool, _, cx| {
                                this.smoothing[plot].enabled = *checked;
                                this.last_smoothing_plot = plot;
                                if this.link_smoothing {
                                    for other in other_frequency_plots(plot) {
                                        this.smoothing[other].enabled = *checked;
                                    }
                                }
                                this.refresh_plots(cx);
                            })),
                    )
                    .child(div().w(px(160.0)).child(
                        Slider::new(&self.smoothing_sliders[plot]).disabled(!smoothing.enabled),
                    ))
                    .child(
                        div()
                            .text_sm()
                            .text_color(if smoothing.enabled {
                                palette::text_muted(cx)
                            } else {
                                palette::text_placeholder(cx)
                            })
                            .child(format!("1/{:.0} octave", smoothing.fractions)),
                    ),
            )
            .when(coherence, |this| {
                this.child(
                    div()
                        .id(("min-coherence-label", pane))
                        .text_sm()
                        .text_color(palette::text_muted(cx))
                        .child("Min. coherence")
                        .tooltip(|window, cx| {
                            gpui_kit::component::tooltip::Tooltip::new(
                                "Hides the live curves where the result changes from one noise \
                                 period to the next, e.g. from room noise. 0 shows everything.",
                            )
                            .build(window, cx)
                        }),
                )
                .child(
                    div()
                        .w(px(100.0))
                        .child(Slider::new(&self.coherence_sliders[plot])),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(palette::text_muted(cx))
                        .child(format!("{:.2}", self.min_coherence)),
                )
            })
            .child(info());
        Some(toolbar)
    }

    /// The plot of `tab`, shown in the `pane`th pane. With all measurements hidden it is
    /// empty; only with none at all is there a hint to measure instead.
    fn render_plot(&self, tab: Tab, pane: usize, cx: &mut Context<Self>) -> AnyElement {
        let nothing_loaded =
            self.live.is_none() && self.all_groups().all(|g| g.measurements.is_empty());
        if nothing_loaded {
            return v_flex()
                .size_full()
                .items_center()
                .justify_center()
                .gap_3()
                .bg(palette::editor(cx))
                .child(
                    Icon::new(gpui_kit::assets::IconName::AudioWaveform)
                        .size(px(48.0))
                        .text_color(palette::border(cx)),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(palette::text_placeholder(cx))
                        .child("No measurements yet."),
                )
                .when(self.job.is_none(), |this| {
                    this.child(
                        Button::new(("empty-new", pane))
                            .small()
                            .icon(IconName::Plus)
                            .label("New measurement")
                            .on_click(cx.listener(|this, _, _, cx| this.new_measurement(cx))),
                    )
                })
                .into_any_element();
        }
        self.plot(tab).clone().into_any_element()
    }

    /// Which parameter the room acoustics plot shows.
    fn render_room_parameters(&self, cx: &mut Context<Self>) -> impl IntoElement {
        Parameter::ALL
            .into_iter()
            .enumerate()
            .fold(
                ButtonGroup::new("room-parameter").xsmall().outline(),
                |group, (ix, parameter)| {
                    group.child(
                        Button::new(("room-parameter", ix))
                            .label(parameter.label())
                            .selected(parameter == self.room_parameter)
                            .tooltip(parameter.name()),
                    )
                },
            )
            .on_click(cx.listener(|this, clicked: &Vec<usize>, _, cx| {
                if let Some(&ix) = clicked.first() {
                    this.room_parameter = Parameter::ALL[ix];
                    this.refresh_plot(Tab::Room, cx);
                    cx.notify();
                }
            }))
    }

    /// A button that opens what the selected room parameter shows and when to use it.
    fn render_room_parameter_info(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let parameter = self.room_parameter;
        explainer(
            "room-parameter-info",
            format!("{} · {}", parameter.label(), parameter.name()),
            "What it shows",
            parameter.description(),
            parameter.when_to_use(),
            cx,
        )
    }

    fn render_status_bar(&self, cx: &App) -> impl IntoElement {
        let total = self.num_measurements();
        let shown = self.num_visible();
        h_flex()
            .h(px(26.0))
            .flex_shrink_0()
            .px_3()
            .gap_3()
            .justify_between()
            .bg(palette::status_bar(cx))
            .border_t_1()
            .border_color(palette::border(cx))
            .text_xs()
            .text_color(palette::text_muted(cx))
            .child(match &self.job {
                Some(job) => h_flex()
                    .gap_2()
                    .child(
                        div().w(px(120.0)).child(
                            Progress::new("status-progress")
                                .small()
                                .value(job.progress() * 100.0),
                        ),
                    )
                    .child("Measuring…"),
                None => h_flex().child(if total == 0 {
                    "No measurements".to_string()
                } else {
                    format!(
                        "{total} measurement{} · {shown} shown",
                        if total == 1 { "" } else { "s" }
                    )
                }),
            })
            .child(
                h_flex()
                    .gap_3()
                    .when(!self.warnings.is_empty(), |this| {
                        this.child(
                            h_flex()
                                .gap_1()
                                .text_color(palette::warning(cx))
                                .child(Icon::new(IconName::TriangleAlert).xsmall())
                                .child(format!(
                                    "{} warning{}",
                                    self.warnings.len(),
                                    if self.warnings.len() == 1 { "" } else { "s" }
                                )),
                        )
                    })
                    .child(
                        h_flex()
                            .gap_1()
                            .child(Icon::new(IconName::Palette).xsmall())
                            .child(
                                div()
                                    .w(px(170.0))
                                    // The arrow keys move the select's cursor; preview the
                                    // theme it lands on, once the list has moved it.
                                    .capture_action({
                                        let preview = self.theme_cursor_preview();
                                        move |_: &SelectUp, _, cx| preview(cx)
                                    })
                                    .capture_action({
                                        let preview = self.theme_cursor_preview();
                                        move |_: &SelectDown, _, cx| preview(cx)
                                    })
                                    .child(
                                        Select::new(&self.theme_select)
                                            .xsmall()
                                            .appearance(false)
                                            .search_placeholder("Search themes")
                                            .menu_width(px(240.0))
                                            .menu_max_h(px(420.0)),
                                    ),
                            ),
                    ),
            )
    }
}

impl Focusable for MeasurementApp {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for MeasurementApp {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        v_flex()
            .id("app")
            .key_context("MeasurementApp")
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &NewMeasurement, _, cx| {
                if this.job.is_none() {
                    this.new_measurement(cx)
                }
            }))
            .on_action(
                cx.listener(|this, _: &ShowMagnitude, _, cx| this.set_tab(Tab::Magnitude, cx)),
            )
            .on_action(cx.listener(|this, _: &ShowPhase, _, cx| this.set_tab(Tab::Phase, cx)))
            .on_action(
                cx.listener(|this, _: &ShowGroupDelay, _, cx| this.set_tab(Tab::GroupDelay, cx)),
            )
            .on_action(cx.listener(|this, _: &ShowImpulse, _, cx| this.set_tab(Tab::Impulse, cx)))
            .on_action(cx.listener(|this, _: &ShowRoom, _, cx| this.set_tab(Tab::Room, cx)))
            .on_action(
                cx.listener(|this, _: &OpenSession, window, cx| this.open_session(window, cx)),
            )
            .on_action(
                cx.listener(|this, _: &SaveSession, window, cx| this.save_session(window, cx)),
            )
            .on_action(
                cx.listener(|this, _: &SaveSessionAs, window, cx| this.save_session_as(window, cx)),
            )
            .on_action(cx.listener(|this, _: &ImportImpulseResponses, window, cx| {
                this.import_impulse_responses(window, cx)
            }))
            .on_action(cx.listener(|this, _: &Back, _, cx| this.go_back(cx)))
            .size_full()
            .bg(palette::editor(cx))
            .text_color(palette::text(cx))
            .child(self.render_title_bar(cx))
            .child(
                div().flex_1().min_h_0().child(
                    h_resizable("main")
                        .child(
                            resizable_panel()
                                .size(px(320.0))
                                .size_range(px(260.0)..px(560.0))
                                .child(
                                    div()
                                        .size_full()
                                        .bg(palette::panel(cx))
                                        .border_r_1()
                                        .border_color(palette::border(cx))
                                        .child(self.render_side_bar(cx)),
                                ),
                        )
                        .child(
                            resizable_panel().child(div().size_full().child(self.render_panes(cx))),
                        ),
                ),
            )
            .child(self.render_status_bar(cx))
    }
}

/// An info button that opens a card on `title`: what it shows or does (`description`, under
/// `heading`), and when to use it.
fn explainer(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    heading: &'static str,
    description: &'static str,
    when_to_use: &'static str,
    cx: &App,
) -> impl IntoElement {
    info_card(
        id,
        title,
        [(heading, description), ("When to use it", when_to_use)],
        cx,
    )
}

/// An info button that opens a card on `title`, with a heading and a text per section.
pub fn info_card<const N: usize>(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    sections: [(&'static str, &'static str); N],
    cx: &App,
) -> impl IntoElement {
    let id = id.into();
    let title: SharedString = title.into();
    let trigger = Button::new(ElementId::Name(format!("{id}-button").into()))
        .ghost()
        .xsmall()
        .icon(Icon::new(IconName::Info).text_color(palette::text_placeholder(cx)))
        .tooltip(format!("About {title}"));
    let section = |heading: &'static str, text: &'static str, cx: &App| {
        v_flex()
            .gap_0p5()
            .child(
                div()
                    .font_medium()
                    .text_color(palette::text(cx))
                    .child(heading),
            )
            .child(div().child(text))
    };
    Popover::new(id).trigger(trigger).content(move |_, _, cx| {
        v_flex()
            .w(px(340.0))
            .gap_2()
            .text_xs()
            .text_color(palette::text_muted(cx))
            .child(
                div()
                    .text_sm()
                    .font_medium()
                    .text_color(palette::text(cx))
                    .child(title.clone()),
            )
            .children(
                sections
                    .into_iter()
                    .map(|(heading, text)| section(heading, text, cx)),
            )
    })
}

/// The warning under the averaging methods when the measurements for a vector average don't
/// look like repeats at one position: why, a line each, wrapped to the side bar.
fn vector_warning(concerns: &[String], cx: &App) -> impl IntoElement {
    let line = |text: SharedString| div().w_full().whitespace_normal().child(text);
    h_flex()
        .w_full()
        .items_start()
        .gap_2()
        .mt_1()
        .p_2()
        .rounded_md()
        .border_1()
        .border_color(palette::warning(cx))
        .text_xs()
        .child(
            div().flex_shrink_0().pt(px(1.0)).child(
                Icon::new(IconName::TriangleAlert)
                    .xsmall()
                    .text_color(palette::warning(cx)),
            ),
        )
        .child(
            v_flex()
                // as wide as there is room for, so the lines wrap instead of running out
                .flex_1()
                .min_w_0()
                .gap_1()
                .child(
                    line("These don't look like repeats at one position.".into())
                        .font_medium()
                        .text_color(palette::warning(cx)),
                )
                .children(concerns.iter().map(|concern| line(concern.clone().into())))
                .child(line(
                    "A vector average cancels where they differ. For different positions, use \
                     the power average."
                        .into(),
                )),
        )
}

/// Tells about something that went wrong with a file.
fn notify_error(message: String, window: &mut Window, cx: &mut App) {
    window.push_notification(Notification::error(message), cx);
}

/// Covers a small checkbox with a filled box and a dash, for "some of them": GPUI Kit's
/// checkbox has no state for that. It catches no mouse, so the checkbox below still works.
fn partly_checked_mark(cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .absolute()
        .top_0()
        .left_0()
        // as big as the box of a small checkbox
        .size(rems(0.875))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme.radius.min(px(4.0)))
        .border_1()
        .border_color(theme.primary)
        .bg(theme.primary)
        .child(
            Icon::new(gpui_kit::assets::IconName::Minus)
                .size(rems(0.625))
                .text_color(theme.primary_foreground),
        )
}

/// Marks where a tab dragged over a plot would go: the half of the pane a split would take,
/// or the whole pane.
fn drop_overlay(target: Target<Tab>, cx: &App) -> impl IntoElement {
    let half = relative(0.5);
    div()
        .absolute()
        .top_0()
        .left_0()
        .size_full()
        .map(|this| match target {
            Target::Split { side: Side::Left } => this.w(half),
            Target::Split { side: Side::Right } => this.left(half).w(half),
            Target::Split { side: Side::Top } => this.h(half),
            Target::Split { side: Side::Bottom } => this.top(half).h(half),
            Target::Tabs { .. } => this,
        })
        .bg(palette::drop_target(cx))
        .border_2()
        .border_color(palette::accent(cx))
}

fn panel_header(title: &'static str, cx: &App) -> impl IntoElement {
    h_flex()
        .h(px(36.0))
        .flex_shrink_0()
        .px_3()
        .border_b_1()
        .border_color(palette::border(cx))
        .text_xs()
        .font_medium()
        .text_color(palette::text_muted(cx))
        .child(title.to_uppercase())
}

/// A notes field with its label.
fn notes_field(notes: &Entity<TextareaState>, cx: &App) -> impl IntoElement {
    v_flex()
        .gap_1()
        .child(
            div()
                .text_xs()
                .font_medium()
                .text_color(palette::text_muted(cx))
                .child("Notes"),
        )
        .child(Textarea::new(notes).h(px(72.0)))
}

/// What the info card of a measurement or a folder shows.
struct Info {
    title: SharedString,
    when: String,
    /// How it was measured, or what came out.
    lines: Vec<SharedString>,
    notes: Entity<TextareaState>,
    note_text: SharedString,
}

/// When the measurements of a folder were measured, given their `dates`: the date if they
/// share it, else from the first to the last.
fn span(dates: impl Iterator<Item = DateTime<Local>> + Clone) -> String {
    let first = dates.clone().min();
    let last = dates.max();
    match (first, last) {
        (Some(first), Some(last)) if first == last => when(first, false),
        (Some(first), Some(last)) if first.date_naive() == last.date_naive() => format!(
            "{}–{}",
            first.format("%A, %-d %B %Y, %H:%M:%S"),
            last.format("%H:%M:%S")
        ),
        (Some(first), Some(last)) => format!(
            "{} – {}",
            first.format("%-d %b %Y, %H:%M"),
            last.format("%-d %b %Y, %H:%M")
        ),
        _ => String::new(),
    }
}

/// How the measurements of a folder were measured, given each one's `about`, if they all were
/// the same way.
fn common_about<'a>(mut abouts: impl Iterator<Item = &'a Rc<[SharedString]>>) -> Vec<SharedString> {
    let Some(first) = abouts.next() else {
        return Vec::new();
    };
    if abouts.all(|about| about == first) {
        first.to_vec()
    } else {
        vec!["Measured in different ways, see each measurement".into()]
    }
}

/// When something was measured: the date and time, or since when it runs live.
fn when(measured: DateTime<Local>, live: bool) -> String {
    if live {
        format!("Live since {}", measured.format("%H:%M:%S"))
    } else {
        measured.format("%A, %-d %B %Y, %H:%M:%S").to_string()
    }
}

/// The line at the left edge of a tab, or of the free space after the last one, shown while
/// a tab dragged over it would go in there. It covers the border between the tabs, so
/// nothing moves.
fn drop_line(group: SharedString, cx: &App) -> impl IntoElement {
    let color = palette::drop_line(cx);
    div()
        .absolute()
        .top_0()
        .bottom_0()
        .left(px(-1.0))
        .w(px(2.0))
        // gpui only applies drag-over styles to elements with a hitbox, and a group hover
        // style is a cheap way to get one; it doesn't catch the mouse
        .group_hover(group.clone(), |style| style)
        .group_drag_over::<DraggedTab>(group, move |style| style.bg(color))
}

/// The info button and the checkbox at the end of a list row, spaced the same in every row
/// so they line up.
fn trailing(info: impl IntoElement, checkbox: impl IntoElement) -> impl IntoElement {
    h_flex().flex_shrink_0().gap_2().child(info).child(checkbox)
}

/// A button that opens the info card: when it was measured, how, and notes to edit. Its
/// tooltip shows the notes, if there are any.
fn info_button(id: impl Into<ElementId>, info: Info, cx: &App) -> impl IntoElement {
    let id = id.into();
    let has_notes = !info.note_text.trim().is_empty();
    let tooltip: SharedString = if has_notes {
        let text = info.note_text.trim();
        match text.char_indices().nth(200) {
            Some((end, _)) => format!("{}…", &text[..end]).into(),
            None => text.to_string().into(),
        }
    } else {
        "Info and notes".into()
    };
    let trigger = Button::new(ElementId::Name(format!("{id}-button").into()))
        .ghost()
        .xsmall()
        .icon(Icon::new(IconName::Info).text_color(palette::text_placeholder(cx)))
        .tooltip(tooltip);
    // a click opens the card, it doesn't toggle the row
    div()
        .id(ElementId::Name(format!("{id}-wrapper").into()))
        .on_click(|_, _, cx| cx.stop_propagation())
        .child(Popover::new(id).trigger(trigger).content(move |_, _, cx| {
            v_flex()
                .w(px(300.0))
                .gap_2()
                .child(div().text_sm().font_medium().child(info.title.clone()))
                .child(
                    h_flex()
                        .gap_1p5()
                        .text_xs()
                        .text_color(palette::text_muted(cx))
                        .child(Icon::new(gpui_kit::assets::IconName::CalendarClock).xsmall())
                        .child(info.when.clone()),
                )
                .when(!info.lines.is_empty(), |this| {
                    this.child(
                        v_flex()
                            .gap_0p5()
                            .text_xs()
                            .text_color(palette::text_muted(cx))
                            .children(info.lines.iter().cloned()),
                    )
                })
                .child(notes_field(&info.notes, cx))
        }))
}

/// Peak level, IR start and peak, shown in a measurement's menu. The times include the device
/// latency, unless a loopback told it.
fn details(response: &Response) -> Vec<SharedString> {
    let sample_rate = response.impulse_response.sample_rate();
    let ms = |samples: f64| samples / sample_rate * 1000.0;
    let start = response.start_time();
    let peak = start + measure::peak_index(&response.impulse_response) as f64;
    let note = if response.latency.is_some() {
        "after the loopback"
    } else {
        "with latency"
    };
    let mut lines = Vec::new();
    if response.coherence.is_some() {
        lines.push("Measured live, with pink noise".into());
    }
    if let Some(peak_db) = response.peak_db {
        let clipping = if response.clips() { ", clipping" } else { "" };
        lines.push(format!("Recording peak: {peak_db:.1} dBFS{clipping}").into());
    }
    // power and dB averages have no impulse response of their own
    if response.origin.has_phase() {
        if response.coherence.is_none() {
            lines.push(format!("IR start: {:.2} ms ({note})", ms(start)).into());
        }
        lines.push(format!("IR peak: {:.2} ms ({note})", ms(peak)).into());
        if let Some(latency) = response.latency {
            lines.push(format!("Device latency: {:.2} ms", ms(latency as f64)).into());
        }
    }
    if let Some(broadband) = response
        .room
        .as_ref()
        .and_then(|room| room.broadband.as_ref())
    {
        let values = |parameters: &[Parameter]| {
            parameters
                .iter()
                .map(|p| {
                    let value = p.value(broadband).map_or("–".into(), |v| p.format(v));
                    format!("{} {value}", p.label())
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let [t20, t30, edt, c50, c80, d50] = Parameter::ALL;
        lines.push(format!("Broadband: {}", values(&[t20, t30, edt])).into());
        lines.push(format!("Broadband: {}", values(&[c50, c80, d50])).into());
    }
    lines
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone as _;

    use super::*;
    // `gpui_kit::*` brings GPUI's test macro, which needs an app
    use core::prelude::v1::test;

    #[test]
    fn dates_are_spelled_out_and_live_tells_since_when() {
        let measured = Local.with_ymd_and_hms(2026, 11, 7, 14, 32, 5).unwrap();
        assert_eq!(when(measured, false), "Saturday, 7 November 2026, 14:32:05");
        assert_eq!(when(measured, true), "Live since 14:32:05");
    }

    #[test]
    fn folders_tell_what_their_measurements_share() {
        let at = |day, hour, minute| {
            Local
                .with_ymd_and_hms(2026, 11, day, hour, minute, 0)
                .unwrap()
        };
        assert_eq!(
            span([at(7, 14, 32), at(7, 14, 32)].into_iter()),
            "Saturday, 7 November 2026, 14:32:00"
        );
        assert_eq!(
            span([at(7, 15, 10), at(7, 14, 32)].into_iter()),
            "Saturday, 7 November 2026, 14:32:00–15:10:00"
        );
        assert_eq!(
            span([at(7, 14, 32), at(8, 9, 10)].into_iter()),
            "7 Nov 2026, 14:32 – 8 Nov 2026, 09:10"
        );
        assert_eq!(span(std::iter::empty()), "");

        let sweep: Rc<[SharedString]> = Rc::new(["Sweep of 1.4 s".into()]);
        let live: Rc<[SharedString]> = Rc::new(["Live, pink noise".into()]);
        assert_eq!(common_about([&sweep, &sweep].into_iter()), sweep.to_vec());
        assert_eq!(
            common_about([&sweep, &live].into_iter()),
            ["Measured in different ways, see each measurement"]
        );
    }
}
