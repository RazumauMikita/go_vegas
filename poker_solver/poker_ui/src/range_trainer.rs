use std::sync::OnceLock;

use poker_core::{combo_index, combo_label, index_to_ranks, Card};

use crate::quiz::{grade_range, QuizVerdict, Rng};
use crate::widgets::{combo_share, fill_range_to_share, range_notation};

pub const PERCENT_PRESETS: [f64; 10] = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeKind {
    Push,
    Call,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrillMode {
    Paint,
    InRange,
    Cutoff,
}

#[derive(Debug, Clone)]
pub struct DrillSettings {
    pub push: bool,
    pub call: bool,
    pub paint: bool,
    pub in_range: bool,
    pub cutoff: bool,
    pub selected_percents: [bool; 10],
    pub question_count: usize,
    pub boundary_hands: bool,
}

#[derive(Debug, Clone)]
pub struct DrillQuestion {
    pub kind: RangeKind,
    pub mode: DrillMode,
    pub percent: f64,
    pub combo: Option<usize>,
    pub truth: [f64; 169],
}

impl Default for DrillSettings {
    fn default() -> Self {
        Self {
            push: true,
            call: true,
            paint: true,
            in_range: true,
            cutoff: true,
            selected_percents: [
                false, true, true, true, true, true, true, true, false, false,
            ],
            question_count: 20,
            boundary_hands: true,
        }
    }
}

impl RangeKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Push => "Push",
            Self::Call => "Call",
        }
    }
}

impl DrillMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Paint => "Закрасить",
            Self::InRange => "В диапазоне?",
            Self::Cutoff => "Процент руки",
        }
    }
}

pub fn ranking(kind: RangeKind) -> &'static [usize] {
    match kind {
        RangeKind::Push => push_ranking(),
        RangeKind::Call => call_ranking(),
    }
}

pub fn range_at(kind: RangeKind, percent: f64) -> [f64; 169] {
    fill_range_to_share(ranking(kind), (percent / 100.0).clamp(0.0, 1.0))
}

pub fn cutoff_percent(kind: RangeKind, combo: usize) -> f64 {
    let mut used = 0.0;
    for &idx in ranking(kind) {
        used += combo_weight(idx);
        if idx == combo {
            return 100.0 * used / 1326.0;
        }
    }
    100.0
}

pub fn hands_in_band(kind: RangeKind, lo: f64, hi: f64) -> Vec<usize> {
    ranking(kind)
        .iter()
        .copied()
        .filter(|&combo| {
            let pct = cutoff_percent(kind, combo);
            pct > lo + 1e-9 && pct <= hi + 1e-9
        })
        .collect()
}

pub fn next_hands(kind: RangeKind, percent: f64, count: usize) -> Vec<usize> {
    ranking(kind)
        .iter()
        .copied()
        .filter(|&combo| cutoff_percent(kind, combo) > percent + 1e-9)
        .take(count)
        .collect()
}

pub fn combo_in_range(range: &[f64; 169], combo: usize) -> bool {
    range.get(combo).copied().unwrap_or(0.0) >= 0.5
}

pub fn parse_combo_label(label: &str) -> Option<usize> {
    let chars: Vec<char> = label.trim().chars().collect();
    if chars.len() < 2 {
        return None;
    }
    let mut high = rank_from_char(chars[0])?;
    let mut low = rank_from_char(chars[1])?;
    if low > high {
        std::mem::swap(&mut high, &mut low);
    }
    let suited = match chars.get(2) {
        Some('s' | 'S') => true,
        Some('o' | 'O') => false,
        None if high == low => false,
        _ => return None,
    };
    if high == low {
        if chars.len() != 2 {
            return None;
        }
        return Some(combo_index([Card::new(high, 0), Card::new(high, 1)]) as usize);
    }
    if chars.len() != 3 {
        return None;
    }
    let low_suit = if suited { 0 } else { 1 };
    Some(combo_index([Card::new(high, 0), Card::new(low, low_suit)]) as usize)
}

pub fn generate_drill(settings: &DrillSettings) -> Result<Vec<DrillQuestion>, String> {
    let kinds = selected_kinds(settings);
    let modes = selected_modes(settings);
    let percents = selected_percents(settings);
    if kinds.is_empty() {
        return Err("выберите Push и/или Call".into());
    }
    if modes.is_empty() {
        return Err("выберите хотя бы один режим".into());
    }
    if percents.is_empty() {
        return Err("выберите хотя бы один процент".into());
    }

    let mut rng = Rng::new();
    let count = settings.question_count.max(1);
    let mut questions = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = kinds[rng.gen_range(0, (kinds.len() - 1) as u64) as usize];
        let mode = modes[rng.gen_range(0, (modes.len() - 1) as u64) as usize];
        let percent = percents[rng.gen_range(0, (percents.len() - 1) as u64) as usize];
        let truth = range_at(kind, percent);
        let combo = match mode {
            DrillMode::Paint => None,
            DrillMode::InRange => Some(pick_in_range_combo(
                kind,
                percent,
                &truth,
                settings.boundary_hands,
                &mut rng,
            )),
            DrillMode::Cutoff => Some(pick_cutoff_combo(kind, settings.boundary_hands, &mut rng)),
        };
        questions.push(DrillQuestion {
            kind,
            mode,
            percent,
            combo,
            truth,
        });
    }
    Ok(questions)
}

pub fn grade_in_range(truth: &[f64; 169], combo: usize, user_in: bool) -> QuizVerdict {
    if user_in == combo_in_range(truth, combo) {
        QuizVerdict::Correct
    } else {
        QuizVerdict::Wrong
    }
}

pub fn grade_cutoff(kind: RangeKind, combo: usize, guessed: f64) -> (QuizVerdict, f64) {
    let truth = cutoff_percent(kind, combo);
    let delta = (guessed - truth).abs();
    let verdict = if delta <= 1.5 {
        QuizVerdict::Correct
    } else if delta <= 4.0 {
        QuizVerdict::Mixed
    } else {
        QuizVerdict::Wrong
    };
    (verdict, truth)
}

pub fn grade_paint(user: &[f64; 169], truth: &[f64; 169]) -> (QuizVerdict, f64) {
    grade_range(user, truth)
}

pub fn missed_and_extra(user: &[f64; 169], truth: &[f64; 169]) -> (String, String) {
    let mut missed = [0.0; 169];
    let mut extra = [0.0; 169];
    for i in 0..169 {
        let in_truth = truth[i] >= 0.5;
        let in_user = user[i] >= 0.5;
        if in_truth && !in_user {
            missed[i] = 1.0;
        } else if in_user && !in_truth {
            extra[i] = 1.0;
        }
    }
    (range_notation(&missed), range_notation(&extra))
}

pub fn question_title(question: &DrillQuestion) -> String {
    match question.mode {
        DrillMode::Paint => format!(
            "Закрасьте {} {:.0}%",
            question.kind.label(),
            question.percent
        ),
        DrillMode::InRange => {
            let hand = question
                .combo
                .map(|idx| combo_label(idx as u8))
                .unwrap_or_else(|| "?".into());
            format!(
                "{} входит в {} {:.0}%?",
                hand,
                question.kind.label(),
                question.percent
            )
        }
        DrillMode::Cutoff => {
            let hand = question
                .combo
                .map(|idx| combo_label(idx as u8))
                .unwrap_or_else(|| "?".into());
            format!("С какого % {} входит в {}?", hand, question.kind.label())
        }
    }
}

pub fn range_summary(kind: RangeKind, percent: f64) -> String {
    let range = range_at(kind, percent);
    let share = combo_share(&range) * 100.0;
    let notation = range_notation(&range);
    if notation.is_empty() {
        format!("{}  {share:.1}%", kind.label())
    } else {
        format!("{}  {share:.1}%  {notation}", kind.label())
    }
}

fn selected_kinds(settings: &DrillSettings) -> Vec<RangeKind> {
    let mut kinds = Vec::new();
    if settings.push {
        kinds.push(RangeKind::Push);
    }
    if settings.call {
        kinds.push(RangeKind::Call);
    }
    kinds
}

fn selected_modes(settings: &DrillSettings) -> Vec<DrillMode> {
    let mut modes = Vec::new();
    if settings.paint {
        modes.push(DrillMode::Paint);
    }
    if settings.in_range {
        modes.push(DrillMode::InRange);
    }
    if settings.cutoff {
        modes.push(DrillMode::Cutoff);
    }
    modes
}

fn selected_percents(settings: &DrillSettings) -> Vec<f64> {
    PERCENT_PRESETS
        .iter()
        .zip(settings.selected_percents.iter())
        .filter(|(_, selected)| **selected)
        .map(|(pct, _)| *pct)
        .collect()
}

fn pick_in_range_combo(
    kind: RangeKind,
    percent: f64,
    truth: &[f64; 169],
    boundary: bool,
    rng: &mut Rng,
) -> usize {
    let mut candidates: Vec<usize> = (0..169)
        .filter(|&combo| {
            let freq = truth[combo];
            freq < 0.02 || freq >= 0.5
        })
        .collect();
    if boundary {
        let band: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&combo| (cutoff_percent(kind, combo) - percent).abs() <= 4.0)
            .collect();
        if !band.is_empty() {
            candidates = band;
        }
    }
    candidates[rng.gen_range(0, (candidates.len().saturating_sub(1)) as u64) as usize]
}

fn pick_cutoff_combo(kind: RangeKind, boundary: bool, rng: &mut Rng) -> usize {
    let mut candidates: Vec<usize> = (0..169).collect();
    if boundary {
        let band: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&combo| {
                let pct = cutoff_percent(kind, combo);
                (4.0..=55.0).contains(&pct)
            })
            .collect();
        if !band.is_empty() {
            candidates = band;
        }
    }
    candidates[rng.gen_range(0, (candidates.len().saturating_sub(1)) as u64) as usize]
}

fn combo_weight(idx: usize) -> f64 {
    let (high, low, suited) = index_to_ranks(idx as u8);
    if high == low {
        6.0
    } else if suited {
        4.0
    } else {
        12.0
    }
}

fn rank_from_char(ch: char) -> Option<u8> {
    match ch {
        '2'..='9' => Some(ch as u8 - b'0'),
        'T' | 't' => Some(10),
        'J' | 'j' => Some(11),
        'Q' | 'q' => Some(12),
        'K' | 'k' => Some(13),
        'A' | 'a' => Some(14),
        _ => None,
    }
}

fn push_ranking() -> &'static [usize] {
    static RANKING: OnceLock<Vec<usize>> = OnceLock::new();
    RANKING.get_or_init(|| ranking_from_scores(PUSH_SC))
}

fn call_ranking() -> &'static [usize] {
    static RANKING: OnceLock<Vec<usize>> = OnceLock::new();
    RANKING.get_or_init(|| ranking_from_scores(CALL_EQUITY))
}

fn ranking_from_scores(items: &[(&str, i32)]) -> Vec<usize> {
    let mut parsed: Vec<(usize, i32, u8, u8, u8)> = items
        .iter()
        .map(|&(label, score)| {
            let idx = parse_combo_label(label).unwrap_or_else(|| panic!("bad combo label {label}"));
            let (high, low, suited) = index_to_ranks(idx as u8);
            let class = if high == low {
                2
            } else if suited {
                1
            } else {
                0
            };
            (idx, score, class, high, low)
        })
        .collect();
    parsed.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(b.2.cmp(&a.2))
            .then(b.3.cmp(&a.3))
            .then(b.4.cmp(&a.4))
    });
    let mut used = [false; 169];
    let mut ranking = Vec::with_capacity(169);
    for (idx, ..) in parsed {
        if used[idx] {
            continue;
        }
        used[idx] = true;
        ranking.push(idx);
    }
    let mut missing: Vec<usize> = (0..169).filter(|&idx| !used[idx]).collect();
    missing.sort_by_key(|&idx| {
        let (high, low, suited) = index_to_ranks(idx as u8);
        let class = if high == low {
            2
        } else if suited {
            1
        } else {
            0
        };
        (
            std::cmp::Reverse(class),
            std::cmp::Reverse(high),
            std::cmp::Reverse(low),
        )
    });
    ranking.extend(missing);
    ranking
}

const PUSH_SC: &[(&str, i32)] = &[
    ("AA", 99990),
    ("KK", 47000),
    ("AKs", 22300),
    ("QQ", 15900),
    ("AKo", 7600),
    ("JJ", 5400),
    ("AQs", 4460),
    ("TT", 3100),
    ("AQo", 2390),
    ("99", 2090),
    ("AJs", 1890),
    ("88", 1570),
    ("ATs", 1450),
    ("AJo", 1220),
    ("77", 1100),
    ("66", 957),
    ("A9s", 945),
    ("ATo", 847),
    ("A8s", 802),
    ("KQs", 755),
    ("KJs", 750),
    ("55", 740),
    ("44", 674),
    ("A9o", 662),
    ("A7s", 660),
    ("A8o", 591),
    ("A6s", 589),
    ("A5s", 580),
    ("33", 564),
    ("A4s", 543),
    ("KQo", 539),
    ("A7o", 525),
    ("KTs", 513),
    ("A3s", 500),
    ("A2s", 488),
    ("A6o", 471),
    ("22", 464),
    ("KJo", 436),
    ("A5o", 435),
    ("K9s", 423),
    ("A4o", 414),
    ("QJs", 398),
    ("KTo", 387),
    ("A3o", 386),
    ("K8s", 369),
    ("A2o", 363),
    ("QTs", 351),
    ("K7s", 349),
    ("K9o", 337),
    ("QJo", 326),
    ("K6s", 320),
    ("JTs", 314),
    ("Q9s", 300),
    ("K5s", 298),
    ("K8o", 296),
    ("QTo", 282),
    ("K4s", 276),
    ("K7o", 274),
    ("J9s", 268),
    ("Q8s", 255),
    ("K3s", 255),
    ("K6o", 252),
    ("K2s", 237),
    ("Q7s", 233),
    ("T9s", 231),
    ("JTo", 228),
    ("K5o", 226),
    ("Q9o", 216),
    ("J8s", 214),
    ("Q6s", 210),
    ("T8s", 204),
    ("K4o", 203),
    ("Q5s", 195),
    ("98s", 193),
    ("J7s", 192),
    ("K3o", 188),
    ("Q8o", 184),
    ("Q4s", 180),
    ("J9o", 179),
    ("T7s", 176),
    ("K2o", 172),
    ("Q3s", 166),
    ("J6s", 165),
    ("97s", 163),
    ("Q2s", 158),
    ("T9o", 158),
    ("J5s", 153),
    ("Q7o", 151),
    ("87s", 150),
    ("T6s", 148),
    ("J8o", 146),
    ("96s", 144),
    ("J4s", 141),
    ("Q6o", 138),
    ("86s", 137),
    ("T8o", 135),
    ("J3s", 132),
    ("Q5o", 129),
    ("76s", 128),
    ("95s", 126),
    ("J7o", 125),
    ("T5s", 124),
    ("Q4o", 120),
    ("J2s", 118),
    ("98o", 117),
    ("85s", 116),
    ("T4s", 114),
    ("T7o", 113),
    ("Q3o", 111),
    ("75s", 109),
    ("J6o", 108),
    ("94s", 106),
    ("97o", 105),
    ("T3s", 104),
    ("Q2o", 103),
    ("84s", 101),
    ("65s", 101),
    ("J5o", 100),
    ("T6o", 98),
    ("93s", 96),
    ("74s", 95),
    ("87o", 94),
    ("T2s", 93),
    ("54s", 93),
    ("J4o", 92),
    ("96o", 91),
    ("64s", 89),
    ("83s", 88),
    ("86o", 86),
    ("J3o", 85),
    ("92s", 84),
    ("73s", 83),
    ("T5o", 82),
    ("53s", 81),
    ("76o", 80),
    ("63s", 78),
    ("J2o", 77),
    ("82s", 76),
    ("85o", 75),
    ("43s", 74),
    ("T4o", 73),
    ("72s", 71),
    ("52s", 70),
    ("95o", 69),
    ("62s", 68),
    ("75o", 67),
    ("42s", 66),
    ("T3o", 65),
    ("84o", 64),
    ("32s", 63),
    ("94o", 62),
    ("74o", 60),
    ("65o", 59),
    ("T2o", 58),
    ("54o", 57),
    ("93o", 56),
    ("64o", 54),
    ("83o", 53),
    ("43o", 51),
    ("92o", 50),
    ("73o", 49),
    ("53o", 47),
    ("82o", 46),
    ("63o", 45),
    ("62o", 44),
    ("42o", 43),
    ("72o", 42),
    ("52o", 40),
    ("32o", 38),
];

const CALL_EQUITY: &[(&str, i32)] = &[
    ("AA", 853),
    ("KK", 824),
    ("QQ", 799),
    ("JJ", 775),
    ("TT", 751),
    ("99", 721),
    ("88", 692),
    ("AKs", 670),
    ("77", 662),
    ("AQs", 661),
    ("AKo", 655),
    ("AJs", 654),
    ("66", 633),
    ("ATs", 647),
    ("AQo", 645),
    ("A9s", 630),
    ("ATo", 627),
    ("55", 603),
    ("A8s", 621),
    ("KQs", 634),
    ("AJo", 636),
    ("A7s", 611),
    ("KJs", 626),
    ("A5s", 599),
    ("A9o", 609),
    ("A6s", 600),
    ("A4s", 589),
    ("A3s", 580),
    ("KQo", 615),
    ("A8o", 599),
    ("44", 628),
    ("A2s", 570),
    ("KTs", 619),
    ("A7o", 589),
    ("A5o", 577),
    ("KJo", 606),
    ("A6o", 578),
    ("QJs", 603),
    ("A4o", 564),
    ("K9s", 600),
    ("A3o", 556),
    ("QTs", 595),
    ("KTo", 599),
    ("A2o", 546),
    ("K8s", 590),
    ("QJo", 581),
    ("33", 610),
    ("K7s", 581),
    ("Q9s", 577),
    ("K9o", 579),
    ("JTs", 575),
    ("QTo", 573),
    ("K6s", 571),
    ("K5s", 561),
    ("22", 585),
    ("K4s", 550),
    ("K3s", 542),
    ("K2s", 533),
    ("Q8s", 566),
    ("Q7s", 555),
    ("Q6s", 546),
    ("Q5s", 537),
    ("Q4s", 526),
    ("Q3s", 518),
    ("Q2s", 508),
    ("J9s", 558),
    ("J8s", 546),
    ("J7s", 535),
    ("J6s", 524),
    ("J5s", 515),
    ("J4s", 504),
    ("J3s", 496),
    ("J2s", 486),
    ("T9s", 543),
    ("T8s", 530),
    ("T7s", 518),
    ("T6s", 507),
    ("T5s", 496),
    ("T4s", 486),
    ("T3s", 477),
    ("T2s", 467),
    ("98s", 512),
    ("97s", 499),
    ("96s", 487),
    ("95s", 476),
    ("94s", 464),
    ("93s", 455),
    ("92s", 445),
    ("87s", 482),
    ("86s", 469),
    ("85s", 457),
    ("84s", 445),
    ("83s", 434),
    ("82s", 424),
    ("76s", 451),
    ("75s", 438),
    ("74s", 426),
    ("73s", 414),
    ("72s", 403),
    ("65s", 422),
    ("64s", 409),
    ("63s", 397),
    ("62s", 386),
    ("54s", 396),
    ("53s", 383),
    ("52s", 372),
    ("43s", 357),
    ("42s", 346),
    ("32s", 331),
    ("K8o", 568),
    ("K7o", 558),
    ("K6o", 548),
    ("K5o", 538),
    ("K4o", 526),
    ("K3o", 517),
    ("K2o", 507),
    ("Q9o", 553),
    ("Q8o", 542),
    ("Q7o", 529),
    ("Q6o", 519),
    ("Q5o", 511),
    ("Q4o", 499),
    ("Q3o", 490),
    ("Q2o", 480),
    ("JTo", 553),
    ("J9o", 534),
    ("J8o", 521),
    ("J7o", 509),
    ("J6o", 497),
    ("J5o", 487),
    ("J4o", 475),
    ("J3o", 466),
    ("J2o", 456),
    ("T9o", 517),
    ("T8o", 504),
    ("T7o", 491),
    ("T6o", 479),
    ("T5o", 467),
    ("T4o", 456),
    ("T3o", 446),
    ("T2o", 436),
    ("98o", 484),
    ("97o", 471),
    ("96o", 458),
    ("95o", 446),
    ("94o", 434),
    ("93o", 424),
    ("92o", 414),
    ("87o", 452),
    ("86o", 438),
    ("85o", 425),
    ("84o", 413),
    ("83o", 402),
    ("82o", 392),
    ("76o", 418),
    ("75o", 405),
    ("74o", 392),
    ("73o", 380),
    ("72o", 368),
    ("65o", 386),
    ("64o", 373),
    ("63o", 361),
    ("62o", 349),
    ("54o", 358),
    ("53o", 345),
    ("52o", 333),
    ("43o", 318),
    ("42o", 306),
    ("32o", 292),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(label: &str) -> usize {
        parse_combo_label(label).unwrap()
    }

    #[test]
    fn parse_roundtrip() {
        for combo in 0..169_u8 {
            let label = combo_label(combo);
            assert_eq!(parse_combo_label(&label), Some(combo as usize), "{label}");
        }
    }

    fn missing_labels(items: &[(&str, i32)]) -> Vec<String> {
        let mut used = [false; 169];
        for &(label, _) in items {
            if let Some(idx) = parse_combo_label(label) {
                used[idx] = true;
            }
        }
        (0..169)
            .filter(|&idx| !used[idx])
            .map(|idx| combo_label(idx as u8))
            .collect()
    }

    #[test]
    fn rankings_cover_all_hands() {
        assert_eq!(
            missing_labels(PUSH_SC),
            Vec::<String>::new(),
            "missing push hands"
        );
        assert_eq!(
            missing_labels(CALL_EQUITY),
            Vec::<String>::new(),
            "missing call hands"
        );
        for kind in [RangeKind::Push, RangeKind::Call] {
            let ranking = ranking(kind);
            assert_eq!(ranking.len(), 169, "{}", kind.label());
            let mut seen = [false; 169];
            for &combo in ranking {
                assert!(!seen[combo], "duplicate in {}", kind.label());
                seen[combo] = true;
            }
            assert!(seen.iter().all(|&seen| seen), "missing in {}", kind.label());
        }
    }

    #[test]
    fn ten_percent_push_has_memorized_cutoffs() {
        let range = range_at(RangeKind::Push, 10.0);
        assert!(combo_in_range(&range, idx("AA")));
        assert!(combo_in_range(&range, idx("77")));
        assert!(combo_in_range(&range, idx("ATo")));
        assert!(combo_in_range(&range, idx("A8s")));
        assert!(combo_in_range(&range, idx("KJs")));
        assert!(!combo_in_range(&range, idx("22")));
        assert!(!combo_in_range(&range, idx("72o")));
        let notation = range_notation(&range);
        assert!(notation.contains("77+") || notation.contains("66+"));
    }

    #[test]
    fn ten_percent_push_and_call_differ() {
        let diffs_at = |pct: f64| {
            let push = range_at(RangeKind::Push, pct);
            let call = range_at(RangeKind::Call, pct);
            (0..169)
                .filter(|&i| combo_in_range(&push, i) != combo_in_range(&call, i))
                .count()
        };
        assert!(
            diffs_at(10.0) >= 1,
            "push/call 10% should not be identical: {} diffs",
            diffs_at(10.0)
        );
        assert!(
            diffs_at(20.0) >= 8,
            "push/call 20% too similar: {} diffs",
            diffs_at(20.0)
        );
        let call10 = range_at(RangeKind::Call, 10.0);
        let push10 = range_at(RangeKind::Push, 10.0);
        assert!(combo_in_range(&call10, idx("44")));
        assert!(!combo_in_range(&push10, idx("44")));
    }

    #[test]
    fn wider_range_is_superset() {
        let tight = range_at(RangeKind::Push, 10.0);
        let wide = range_at(RangeKind::Push, 20.0);
        for i in 0..169 {
            if combo_in_range(&tight, i) {
                assert!(combo_in_range(&wide, i), "{}", combo_label(i as u8));
            }
        }
    }

    #[test]
    fn aa_enters_immediately_junk_enters_last() {
        assert!(cutoff_percent(RangeKind::Push, idx("AA")) < 1.0);
        assert!(cutoff_percent(RangeKind::Call, idx("AA")) < 1.0);
        assert!(cutoff_percent(RangeKind::Push, idx("72o")) > 90.0);
        assert!(cutoff_percent(RangeKind::Call, idx("32o")) > 90.0);
    }

    #[test]
    fn grades_in_range_and_cutoff() {
        let truth = range_at(RangeKind::Push, 10.0);
        assert_eq!(
            grade_in_range(&truth, idx("AA"), true),
            QuizVerdict::Correct
        );
        assert_eq!(grade_in_range(&truth, idx("72o"), true), QuizVerdict::Wrong);
        let (verdict, truth_pct) = grade_cutoff(RangeKind::Push, idx("AA"), 0.5);
        assert_eq!(verdict, QuizVerdict::Correct);
        assert!(truth_pct < 1.0);
        let (verdict, _) = grade_cutoff(RangeKind::Push, idx("AA"), 40.0);
        assert_eq!(verdict, QuizVerdict::Wrong);
    }

    #[test]
    fn generate_drill_uses_selected_settings() {
        let settings = DrillSettings {
            call: false,
            in_range: false,
            cutoff: false,
            question_count: 6,
            ..DrillSettings::default()
        };
        let questions = generate_drill(&settings).unwrap();
        assert_eq!(questions.len(), 6);
        assert!(questions.iter().all(|q| q.kind == RangeKind::Push));
        assert!(questions.iter().all(|q| q.mode == DrillMode::Paint));
    }
}
