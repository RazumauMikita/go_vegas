use egui::{Align2, Color32, Context, RichText, Sense, Ui};
use poker_core::combo_label;

use crate::quiz::QuizVerdict;
use crate::range_trainer::{
    combo_in_range, cutoff_percent, generate_drill, grade_cutoff, grade_in_range, grade_paint,
    hands_in_band, missed_and_extra, next_hands, question_title, range_at, range_summary,
    DrillMode, DrillQuestion, DrillSettings, RangeKind, PERCENT_PRESETS,
};
use crate::widgets::{combo_share, range_diff_matrix_ui, range_matrix_ui, MatrixMode};

const GREEN: Color32 = Color32::from_rgb(46, 160, 67);
const RED: Color32 = Color32::from_rgb(200, 60, 60);
const MIXED: Color32 = Color32::from_rgb(210, 150, 20);
const TEXT_FAINT: Color32 = Color32::from_rgb(120, 120, 120);

enum RangeView {
    Study,
    Playing,
    Results,
}

struct DrillSession {
    questions: Vec<DrillQuestion>,
    index: usize,
    verdicts: Vec<Option<QuizVerdict>>,
    scores: Vec<Option<f64>>,
    user_range: [f64; 169],
    user_in: Option<bool>,
    user_pct: f64,
    revealed: bool,
}

pub struct RangeTab {
    view: RangeView,
    study_kind: RangeKind,
    study_pct: f64,
    setup_open: bool,
    setup: DrillSettings,
    session: Option<DrillSession>,
    error: Option<String>,
}

impl Default for RangeTab {
    fn default() -> Self {
        Self {
            view: RangeView::Study,
            study_kind: RangeKind::Push,
            study_pct: 10.0,
            setup_open: false,
            setup: DrillSettings::default(),
            session: None,
            error: None,
        }
    }
}

impl RangeTab {
    pub fn ui(&mut self, ctx: &Context) {
        self.handle_shortcuts(ctx);
        self.draw_setup_modal(ctx);

        egui::TopBottomPanel::top("range_toolbar")
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(ctx.style().visuals.extreme_bg_color)
                    .inner_margin(egui::Margin::symmetric(8.0, 6.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.set_min_height(24.0);
                    match self.view {
                        RangeView::Study => {
                            let _ = ui.selectable_label(true, "Учёба");
                            if ui.selectable_label(false, "Тренировка").clicked() {
                                self.setup_open = true;
                                self.error = None;
                            }
                        }
                        RangeView::Playing => {
                            if let Some(session) = &self.session {
                                ui.label(format!(
                                    "Вопрос {} / {}",
                                    session.index + 1,
                                    session.questions.len()
                                ));
                                ui.separator();
                                ui.label(score_label(session));
                            }
                            if ui.button("Завершить").clicked() {
                                self.view = RangeView::Results;
                            }
                        }
                        RangeView::Results => {
                            if ui.button("К учёбе").clicked() {
                                self.session = None;
                                self.view = RangeView::Study;
                            }
                            if ui.button("Ещё раз").clicked() {
                                self.start_drill();
                            }
                        }
                    }
                    if let Some(error) = &self.error {
                        ui.colored_label(Color32::RED, error);
                    }
                });
            });

        match self.view {
            RangeView::Study => self.draw_study(ctx),
            RangeView::Playing => self.draw_play(ctx),
            RangeView::Results => self.draw_results(ctx),
        }
    }

    fn start_drill(&mut self) {
        match generate_drill(&self.setup) {
            Ok(questions) => {
                let n = questions.len();
                self.session = Some(DrillSession {
                    verdicts: vec![None; n],
                    scores: vec![None; n],
                    questions,
                    index: 0,
                    user_range: [0.0; 169],
                    user_in: None,
                    user_pct: 10.0,
                    revealed: false,
                });
                self.view = RangeView::Playing;
                self.setup_open = false;
                self.error = None;
            }
            Err(message) => self.error = Some(message),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &Context) {
        if !matches!(self.view, RangeView::Playing) {
            return;
        }
        let (yes, no, next) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Y)
                    || i.key_pressed(egui::Key::I)
                    || i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::N)
                    || i.key_pressed(egui::Key::O)
                    || i.key_pressed(egui::Key::Num0),
                i.key_pressed(egui::Key::Enter) || i.key_pressed(egui::Key::Space),
            )
        });
        let mode = self
            .session
            .as_ref()
            .map(|session| session.questions[session.index].mode);
        let revealed = self.session.as_ref().is_some_and(|s| s.revealed);
        if revealed && next {
            self.advance();
            return;
        }
        match mode {
            Some(DrillMode::InRange) if !revealed => {
                if yes {
                    self.answer_in_range(true);
                }
                if no {
                    self.answer_in_range(false);
                }
            }
            Some(DrillMode::Paint | DrillMode::Cutoff) if !revealed && next => {
                self.check_current();
            }
            _ => {}
        }
    }

    fn check_current(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.revealed {
            return;
        }
        let question = &session.questions[session.index];
        match question.mode {
            DrillMode::Paint => {
                let (verdict, accuracy) = grade_paint(&session.user_range, &question.truth);
                session.verdicts[session.index] = Some(verdict);
                session.scores[session.index] = Some(accuracy);
                session.revealed = true;
            }
            DrillMode::Cutoff => {
                let combo = question.combo.unwrap_or(0);
                let (verdict, truth) = grade_cutoff(question.kind, combo, session.user_pct);
                session.verdicts[session.index] = Some(verdict);
                session.scores[session.index] =
                    Some(1.0 - (session.user_pct - truth).abs() / 100.0);
                session.revealed = true;
            }
            DrillMode::InRange => {}
        }
    }

    fn answer_in_range(&mut self, user_in: bool) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.revealed {
            return;
        }
        let question = &session.questions[session.index];
        if question.mode != DrillMode::InRange {
            return;
        }
        let combo = question.combo.unwrap_or(0);
        session.user_in = Some(user_in);
        session.verdicts[session.index] = Some(grade_in_range(&question.truth, combo, user_in));
        session.revealed = true;
    }

    fn advance(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if !session.revealed {
            return;
        }
        if session.index + 1 >= session.questions.len() {
            self.view = RangeView::Results;
            return;
        }
        session.index += 1;
        session.user_range = [0.0; 169];
        session.user_in = None;
        session.user_pct = session.questions[session.index].percent;
        session.revealed = false;
    }

    fn draw_study(&mut self, ctx: &Context) {
        let kind = self.study_kind;
        let pct = self.study_pct;
        let range = range_at(kind, pct);
        let entering = hands_in_band(kind, (pct - 2.0).max(0.0), pct);
        let upcoming = next_hands(kind, pct, 8);

        egui::SidePanel::left("range_study_left")
            .resizable(true)
            .default_width(280.0)
            .width_range(240.0..=360.0)
            .show(ctx, |ui| {
                ui.heading("Диапазон");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(self.study_kind == RangeKind::Push, "Push")
                        .on_hover_text("Sklansky-Chubukov: Ax и suited раньше пар")
                        .clicked()
                    {
                        self.study_kind = RangeKind::Push;
                    }
                    if ui
                        .selectable_label(self.study_kind == RangeKind::Call, "Call")
                        .on_hover_text("Эквити vs random: пары и broadway раньше")
                        .clicked()
                    {
                        self.study_kind = RangeKind::Call;
                    }
                });
                ui.add_space(8.0);
                ui.label("Процент");
                ui.spacing_mut().slider_width = ui.available_width().max(80.0);
                ui.add(egui::Slider::new(&mut self.study_pct, 0.0..=100.0).show_value(false));
                ui.add(
                    egui::DragValue::new(&mut self.study_pct)
                        .range(0.0..=100.0)
                        .suffix("%")
                        .max_decimals(1)
                        .speed(0.5),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for preset in PERCENT_PRESETS {
                        let selected = (self.study_pct - preset).abs() < 0.05;
                        if ui
                            .selectable_label(selected, format!("{preset:.0}"))
                            .clicked()
                        {
                            self.study_pct = preset;
                        }
                    }
                });
                ui.add_space(10.0);
                ui.label(RichText::new(range_summary(kind, pct)).small());
                ui.add_space(12.0);
                if ui
                    .add_sized(
                        egui::vec2(ui.available_width(), 32.0),
                        egui::Button::new("Тренировка"),
                    )
                    .clicked()
                {
                    self.setup_open = true;
                    self.error = None;
                }
            });

        egui::SidePanel::right("range_study_right")
            .resizable(true)
            .default_width(220.0)
            .width_range(180.0..=320.0)
            .show(ctx, |ui| {
                ui.heading("Граница");
                ui.label(
                    RichText::new(format!("Входят на {:.0}–{:.0}%", (pct - 2.0).max(0.0), pct))
                        .small()
                        .weak(),
                );
                ui.add_space(4.0);
                if entering.is_empty() {
                    ui.label(RichText::new("нет новых рук").weak());
                } else {
                    for combo in entering {
                        let hand = combo_label(combo as u8);
                        let cut = cutoff_percent(kind, combo);
                        ui.horizontal(|ui| {
                            ui.strong(hand);
                            ui.label(RichText::new(format!("{cut:.1}%")).small().color(TEXT_FAINT));
                        });
                    }
                }
                ui.add_space(12.0);
                ui.label(RichText::new("Следующие").strong());
                for combo in upcoming {
                    let hand = combo_label(combo as u8);
                    let cut = cutoff_percent(kind, combo);
                    ui.horizontal(|ui| {
                        ui.label(hand);
                        ui.label(RichText::new(format!("{cut:.1}%")).small().color(TEXT_FAINT));
                    });
                }
                if kind == RangeKind::Push {
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Call на том же % — другие руки: больше пар и broadway, меньше слабого Ax.")
                            .small()
                            .weak(),
                    );
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.label(RichText::new(format!("{}  {:.1}%", kind.label(), pct)).heading());
            ui.add_space(6.0);
            let mut study_range = range;
            draw_square_matrix(ui, &mut study_range, false, None);
        });
    }

    fn draw_play(&mut self, ctx: &Context) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let question = session.questions[session.index].clone();
        let revealed = session.revealed;
        let user_range = session.user_range;
        let user_pct = session.user_pct;
        let verdict = session.verdicts[session.index];
        let score = session.scores[session.index];
        let user_in = session.user_in;

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.label(RichText::new(question_title(&question)).heading());
            ui.label(
                RichText::new("Push и Call на одном проценте — разные руки")
                    .small()
                    .weak(),
            );
            ui.add_space(8.0);

            match question.mode {
                DrillMode::Paint => {
                    self.draw_paint(ui, &question, revealed, user_range, verdict, score)
                }
                DrillMode::InRange => self.draw_in_range(ui, &question, revealed, user_in, verdict),
                DrillMode::Cutoff => self.draw_cutoff(ui, &question, revealed, user_pct, verdict),
            }
        });
    }

    fn draw_paint(
        &mut self,
        ui: &mut Ui,
        question: &DrillQuestion,
        revealed: bool,
        mut user_range: [f64; 169],
        verdict: Option<QuizVerdict>,
        score: Option<f64>,
    ) {
        if revealed {
            draw_verdict(ui, verdict);
            ui.label(format!(
                "Совпадение: {:.0}%   цель {:.1}%   ваш {:.1}%",
                score.unwrap_or(0.0) * 100.0,
                combo_share(&question.truth) * 100.0,
                combo_share(&user_range) * 100.0
            ));
            let (missed, extra) = missed_and_extra(&user_range, &question.truth);
            if !missed.is_empty() {
                ui.label(RichText::new(format!("Пропуск: {missed}")).color(MIXED));
            }
            if !extra.is_empty() {
                ui.label(RichText::new(format!("Лишние: {extra}")).color(RED));
            }
            ui.label(RichText::new(range_summary(question.kind, question.percent)).small());
            ui.add_space(6.0);
            let width = matrix_side(ui);
            ui.allocate_ui(egui::vec2(width, width + 56.0), |ui| {
                range_diff_matrix_ui(ui, &question.truth, &user_range, "Ответ");
            });
            self.next_button(ui);
        } else {
            ui.label(format!(
                "Ваш диапазон: {:.1}%   цель: {:.0}%",
                combo_share(&user_range) * 100.0,
                question.percent
            ));
            ui.add_space(4.0);
            draw_square_matrix(ui, &mut user_range, true, None);
            if let Some(session) = self.session.as_mut() {
                session.user_range = user_range;
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Очистить").clicked() {
                    if let Some(session) = self.session.as_mut() {
                        session.user_range = [0.0; 169];
                    }
                }
                if ui
                    .add_sized(egui::vec2(140.0, 36.0), egui::Button::new("Проверить"))
                    .clicked()
                {
                    self.check_current();
                }
            });
        }
    }

    fn draw_in_range(
        &mut self,
        ui: &mut Ui,
        question: &DrillQuestion,
        revealed: bool,
        user_in: Option<bool>,
        verdict: Option<QuizVerdict>,
    ) {
        let combo = question.combo.unwrap_or(0);
        let hand = combo_label(combo as u8);
        ui.add_space(12.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(hand).size(54.0).strong());
            ui.label(format!(
                "{}  {:.0}%",
                question.kind.label(),
                question.percent
            ));
        });
        ui.add_space(16.0);
        if revealed {
            draw_verdict(ui, verdict);
            let actually = combo_in_range(&question.truth, combo);
            let user = match user_in {
                Some(true) => "в диапазоне",
                Some(false) => "не входит",
                None => "—",
            };
            ui.label(format!(
                "Вы: {user}  ·  верно: {}  ·  входит с {:.1}%",
                if actually {
                    "входит"
                } else {
                    "не входит"
                },
                cutoff_percent(question.kind, combo)
            ));
            ui.add_space(8.0);
            let mut truth = question.truth;
            draw_square_matrix(ui, &mut truth, false, Some(combo));
            self.next_button(ui);
        } else {
            ui.horizontal(|ui| {
                let pad = (ui.available_width() - 252.0).max(0.0) * 0.5;
                ui.add_space(pad);
                if ui
                    .add_sized(egui::vec2(120.0, 40.0), egui::Button::new("Входит"))
                    .clicked()
                {
                    self.answer_in_range(true);
                }
                if ui
                    .add_sized(egui::vec2(120.0, 40.0), egui::Button::new("Не входит"))
                    .clicked()
                {
                    self.answer_in_range(false);
                }
            });
            ui.label(
                RichText::new("Y / I — входит,  N / O — не входит")
                    .small()
                    .weak(),
            );
        }
    }

    fn draw_cutoff(
        &mut self,
        ui: &mut Ui,
        question: &DrillQuestion,
        revealed: bool,
        mut user_pct: f64,
        verdict: Option<QuizVerdict>,
    ) {
        let combo = question.combo.unwrap_or(0);
        let hand = combo_label(combo as u8);
        ui.add_space(8.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(hand).size(54.0).strong());
            ui.label(format!("минимальный % для {}", question.kind.label()));
        });
        ui.add_space(12.0);
        if revealed {
            draw_verdict(ui, verdict);
            ui.label(format!(
                "Вы: {:.1}%  ·  верно: {:.1}%",
                user_pct,
                cutoff_percent(question.kind, combo)
            ));
            ui.add_space(8.0);
            let mut truth = range_at(question.kind, cutoff_percent(question.kind, combo));
            draw_square_matrix(ui, &mut truth, false, Some(combo));
            self.next_button(ui);
        } else {
            ui.horizontal(|ui| {
                ui.label("Процент");
                ui.spacing_mut().slider_width = (ui.available_width() - 90.0).max(120.0);
                ui.add(
                    egui::Slider::new(&mut user_pct, 0.0..=100.0)
                        .show_value(false)
                        .clamping(egui::SliderClamping::Edits),
                );
                ui.add(
                    egui::DragValue::new(&mut user_pct)
                        .range(0.0..=100.0)
                        .suffix("%")
                        .max_decimals(1)
                        .speed(0.5),
                );
            });
            if let Some(session) = self.session.as_mut() {
                session.user_pct = user_pct;
            }
            ui.add_space(8.0);
            if ui
                .add_sized(egui::vec2(140.0, 36.0), egui::Button::new("Проверить"))
                .clicked()
            {
                self.check_current();
            }
        }
    }

    fn next_button(&mut self, ui: &mut Ui) {
        ui.add_space(8.0);
        if ui
            .add_sized(egui::vec2(140.0, 36.0), egui::Button::new("Дальше"))
            .clicked()
        {
            self.advance();
        }
    }

    fn draw_results(&mut self, ctx: &Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(session) = self.session.as_ref() else {
                return;
            };
            ui.heading("Результат");
            ui.add_space(6.0);
            ui.label(score_label(session));
            ui.add_space(12.0);
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for (index, question) in session.questions.iter().enumerate() {
                        let verdict = session.verdicts.get(index).copied().flatten();
                        let mark = match verdict {
                            Some(QuizVerdict::Correct) => ("Верно", GREEN),
                            Some(QuizVerdict::Mixed) => ("Смешанно", MIXED),
                            Some(QuizVerdict::Wrong) => ("Ошибка", RED),
                            None => ("Пропуск", Color32::GRAY),
                        };
                        let extra = match question.mode {
                            DrillMode::Paint => session
                                .scores
                                .get(index)
                                .copied()
                                .flatten()
                                .map(|score| format!("{:.0}%", score * 100.0))
                                .unwrap_or_else(|| "—".into()),
                            DrillMode::InRange | DrillMode::Cutoff => question
                                .combo
                                .map(|combo| combo_label(combo as u8))
                                .unwrap_or_else(|| "—".into()),
                        };
                        ui.horizontal(|ui| {
                            ui.colored_label(mark.1, format!("{:>2}. {}", index + 1, mark.0));
                            ui.label(format!(
                                "{}  {} {:.0}%  {extra}",
                                question.mode.label(),
                                question.kind.label(),
                                question.percent
                            ));
                        });
                    }
                });
        });
    }

    fn draw_setup_modal(&mut self, ctx: &Context) {
        if !self.setup_open {
            return;
        }
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("range_modal_dim"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, 0.0, Color32::from_black_alpha(90));
            });

        let mut open = true;
        let mut start = false;
        let mut cancel = false;
        egui::Window::new("Настройки тренажёра")
            .id(egui::Id::new("range_setup_window"))
            .order(egui::Order::Foreground)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .default_size(egui::vec2(520.0, 420.0))
            .show(ctx, |ui| {
                ui.set_min_width(500.0);
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);

                ui.horizontal(|ui| {
                    ui.label("Тип:");
                    ui.checkbox(&mut self.setup.push, "Push");
                    ui.checkbox(&mut self.setup.call, "Call");
                });
                ui.label(
                    RichText::new("На одном проценте в пуше и колле разные руки.")
                        .small()
                        .weak(),
                );

                ui.horizontal(|ui| {
                    ui.label("Режим:");
                    ui.checkbox(&mut self.setup.paint, "Закрасить");
                    ui.checkbox(&mut self.setup.in_range, "В диапазоне?");
                    ui.checkbox(&mut self.setup.cutoff, "Процент руки");
                });
                ui.label(
                    RichText::new(
                        "Закрасить матрицу · рука входит или нет · с какого % рука появляется",
                    )
                    .small()
                    .weak(),
                );

                ui.horizontal_wrapped(|ui| {
                    ui.label("Проценты:");
                    for (index, preset) in PERCENT_PRESETS.iter().enumerate() {
                        ui.checkbox(
                            &mut self.setup.selected_percents[index],
                            format!("{preset:.0}"),
                        );
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Вопросов:");
                    ui.add(
                        egui::DragValue::new(&mut self.setup.question_count)
                            .range(1..=100)
                            .speed(1.0),
                    );
                });
                ui.checkbox(&mut self.setup.boundary_hands, "больше пограничных рук")
                    .on_hover_text(
                        "Спрашивать руки около выбранного процента — их как раз легко забыть",
                    );

                ui.add_space(8.0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_sized(egui::vec2(88.0, 26.0), egui::Button::new("Старт"))
                        .clicked()
                    {
                        start = true;
                    }
                    if ui
                        .add_sized(egui::vec2(88.0, 26.0), egui::Button::new("Отмена"))
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });

        if start {
            self.start_drill();
        } else if !open || cancel {
            self.setup_open = false;
        }
    }
}

fn draw_square_matrix(
    ui: &mut Ui,
    range: &mut [f64; 169],
    editable: bool,
    highlight: Option<usize>,
) {
    let side = matrix_side(ui);
    let mut mode = MatrixMode::Frequency;
    ui.allocate_ui(egui::vec2(side, side + 32.0), |ui| {
        range_matrix_ui(
            ui, range, None, &mut mode, "", editable, true, false, highlight,
        );
    });
}

fn matrix_side(ui: &Ui) -> f32 {
    let avail_h = (ui.available_height() - 72.0).max(240.0);
    ui.available_width().min(avail_h).max(240.0)
}

fn draw_verdict(ui: &mut Ui, verdict: Option<QuizVerdict>) {
    match verdict {
        Some(QuizVerdict::Correct) => {
            ui.colored_label(GREEN, RichText::new("Верно").strong());
        }
        Some(QuizVerdict::Mixed) => {
            ui.colored_label(MIXED, RichText::new("Смешанно").strong());
        }
        Some(QuizVerdict::Wrong) => {
            ui.colored_label(RED, RichText::new("Ошибка").strong());
        }
        None => {}
    }
}

fn score_label(session: &DrillSession) -> String {
    let mut correct = 0;
    let mut mixed = 0;
    let mut wrong = 0;
    for verdict in session.verdicts.iter().flatten() {
        match verdict {
            QuizVerdict::Correct => correct += 1,
            QuizVerdict::Mixed => mixed += 1,
            QuizVerdict::Wrong => wrong += 1,
        }
    }
    format!("Верно {correct} · смешанно {mixed} · ошибки {wrong}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_opens_study_at_ten_percent_push() {
        let tab = RangeTab::default();
        assert!(matches!(tab.view, RangeView::Study));
        assert_eq!(tab.study_kind, RangeKind::Push);
        assert!((tab.study_pct - 10.0).abs() < 1e-9);
    }
}
