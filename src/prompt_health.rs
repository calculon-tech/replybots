//! Privacy-safe reply classification, deterministic prompt scoring, and
//! actionable prompt improvement suggestions.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub const MIN_SAMPLE_SIZE: u64 = 10;
const MAX_SUGGESTIONS: usize = 3;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplyOutcome {
    Resolved,
    FollowUp,
    StaticRuleHit,
    Clarification,
    Handoff,
    HumanTakeover,
    UnansweredGap,
    RiskGate,
    Frustrated,
}

impl ReplyOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            ReplyOutcome::Resolved => "resolved",
            ReplyOutcome::FollowUp => "follow_up",
            ReplyOutcome::StaticRuleHit => "static_rule_hit",
            ReplyOutcome::Clarification => "clarification",
            ReplyOutcome::Handoff => "handoff",
            ReplyOutcome::HumanTakeover => "human_takeover",
            ReplyOutcome::UnansweredGap => "unanswered_gap",
            ReplyOutcome::RiskGate => "risk_gate",
            ReplyOutcome::Frustrated => "frustrated",
        }
    }

    pub fn from_wire(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "resolved" | "resolved_or_satisfied" | "satisfied" => Some(ReplyOutcome::Resolved),
            "follow_up" | "follow_up_question" => Some(ReplyOutcome::FollowUp),
            "static_rule_hit" | "canned_reply" => Some(ReplyOutcome::StaticRuleHit),
            "clarification" | "clarification_needed" => Some(ReplyOutcome::Clarification),
            "handoff" | "handoff_needed" => Some(ReplyOutcome::Handoff),
            "human_takeover" => Some(ReplyOutcome::HumanTakeover),
            "unanswered_gap" | "unanswered" | "info_gap" => Some(ReplyOutcome::UnansweredGap),
            "risk_gate" => Some(ReplyOutcome::RiskGate),
            "frustrated" | "frustrated_or_correction" | "correction" => {
                Some(ReplyOutcome::Frustrated)
            }
            _ => None,
        }
    }

    /// Effectiveness weight in `[0.0, 1.0]` used by the deterministic score formula.
    fn effectiveness_weight(self) -> f64 {
        match self {
            ReplyOutcome::Resolved | ReplyOutcome::StaticRuleHit | ReplyOutcome::FollowUp => 1.0,
            ReplyOutcome::Clarification => 0.55,
            ReplyOutcome::Handoff => 0.45,
            ReplyOutcome::HumanTakeover => 0.35,
            ReplyOutcome::UnansweredGap | ReplyOutcome::RiskGate => 0.20,
            ReplyOutcome::Frustrated => 0.0,
        }
    }

    fn is_resolved_like(self) -> bool {
        matches!(
            self,
            ReplyOutcome::Resolved | ReplyOutcome::StaticRuleHit | ReplyOutcome::FollowUp
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationRecord {
    pub id: String,
    pub user_id: String,
    pub channel_account_id: String,
    pub prompt_revision: u32,
    pub outcome: ReplyOutcome,
    pub topic: Option<String>,
    pub deterministic_flag: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptSuggestion {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggested_match_rule: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PromptHealthView {
    pub prompt_revision: u32,
    pub sample_size: u64,
    pub min_sample_size: u64,
    pub score: Option<u8>,
    pub resolution_rate: Option<u8>,
    pub suggestions: Vec<PromptSuggestion>,
}

/// Normalize a classifier topic into a short, privacy-safe category label
/// (lowercase letters/digits/spaces, <= 32 chars). Rejects anything that looks
/// like an email, phone number, or URL.
pub fn sanitize_topic(raw: &str) -> Option<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty()
        || trimmed.contains('@')
        || trimmed.contains("http")
        || trimmed.chars().filter(|c| c.is_ascii_digit()).count() >= 5
    {
        return None;
    }
    let cleaned: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == ' ' {
                c
            } else if c == '_' || c == '-' {
                ' '
            } else {
                ' '
            }
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() < 2 || collapsed == "none" || collapsed == "null" || collapsed == "general" {
        return None;
    }
    let bounded: String = collapsed.chars().take(32).collect();
    Some(bounded)
}

/// Deterministically compute prompt effectiveness score and top improvement
/// suggestions from privacy-safe classification records for a single revision.
pub fn compute_prompt_health(
    prompt_revision: u32,
    records: &[ClassificationRecord],
) -> PromptHealthView {
    let sample_size = records.len() as u64;
    if sample_size == 0 {
        return PromptHealthView {
            prompt_revision,
            sample_size: 0,
            min_sample_size: MIN_SAMPLE_SIZE,
            score: None,
            resolution_rate: None,
            suggestions: Vec::new(),
        };
    }

    let mut weight_sum = 0.0_f64;
    let mut resolved_count = 0_u64;
    let mut risk_gate_count = 0_u64;
    let mut friction_count = 0_u64;
    let mut takeover_count = 0_u64;
    let mut gap_topics: HashMap<String, u64> = HashMap::new();

    for rec in records {
        weight_sum += rec.outcome.effectiveness_weight();
        if rec.outcome.is_resolved_like() {
            resolved_count += 1;
        }
        match rec.outcome {
            ReplyOutcome::RiskGate => risk_gate_count += 1,
            ReplyOutcome::Frustrated | ReplyOutcome::Clarification => friction_count += 1,
            ReplyOutcome::HumanTakeover => takeover_count += 1,
            _ => {}
        }
        if matches!(
            rec.outcome,
            ReplyOutcome::UnansweredGap | ReplyOutcome::Clarification | ReplyOutcome::Handoff
        ) {
            if let Some(ref topic) = rec.topic {
                if let Some(clean) = sanitize_topic(topic) {
                    *gap_topics.entry(clean).or_insert(0) += 1;
                }
            }
        }
    }

    let (score, resolution_rate) = if sample_size >= MIN_SAMPLE_SIZE {
        let s = ((weight_sum / (sample_size as f64)) * 100.0).round() as i64;
        let r = (((resolved_count as f64) / (sample_size as f64)) * 100.0).round() as i64;
        (Some(s.clamp(0, 100) as u8), Some(r.clamp(0, 100) as u8))
    } else {
        (None, None)
    };

    let mut suggestions: Vec<(u64, PromptSuggestion)> = Vec::new();

    // 1. Recurring unanswered / handoff topics
    let topic_threshold = if sample_size < 25 { 2 } else { 3 };
    let mut sorted_topics: Vec<(String, u64)> = gap_topics.into_iter().collect();
    sorted_topics.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (topic, count) in sorted_topics.into_iter().take(2) {
        if count >= topic_threshold {
            let slug = topic.replace(' ', "_");
            let is_rule = count >= 3;
            suggestions.push((
                count * 10 + 5,
                PromptSuggestion {
                    id: format!("topic:{slug}"),
                    kind: if is_rule {
                        "add_rule".to_string()
                    } else {
                        "prompt_gap".to_string()
                    },
                    title: format!("Customers often ask about {topic}"),
                    detail: if is_rule {
                        format!(
                            "{count} recent replies hit a gap on \"{topic}\". Add a static rule or cover it in your prompt."
                        )
                    } else {
                        format!(
                            "{count} recent replies needed help with \"{topic}\". Include clear details in your prompt."
                        )
                    },
                    topic: Some(topic.clone()),
                    suggested_match_rule: Some(format!("Customer asks about {topic}")),
                },
            ));
        }
    }

    // 2. Risk gate trips (pricing / commitment language)
    let risk_ratio = (risk_gate_count as f64) / (sample_size as f64);
    if risk_gate_count >= 2 && (risk_ratio >= 0.12 || risk_gate_count >= 3) {
        suggestions.push((
            risk_gate_count * 12,
            PromptSuggestion {
                id: "risk_gate".to_string(),
                kind: "risk_gate".to_string(),
                title: "Replies are being held back for pricing or promises".to_string(),
                detail: format!(
                    "{risk_gate_count} drafts triggered the safety hold (prices, refunds, or commitments). Clarify what the bot can quote vs. hand over."
                ),
                topic: Some("pricing and policies".to_string()),
                suggested_match_rule: None,
            },
        ));
    }

    // 3. Clarification / frustration friction
    let friction_ratio = (friction_count as f64) / (sample_size as f64);
    if friction_count >= 3 && friction_ratio >= 0.25 {
        suggestions.push((
            friction_count * 8,
            PromptSuggestion {
                id: "clarity".to_string(),
                kind: "clarity".to_string(),
                title: "Customers frequently ask for clarification".to_string(),
                detail: "Tighten instructions so replies stay direct and give a clear next step."
                    .to_string(),
                topic: None,
                suggested_match_rule: None,
            },
        ));
    }

    // 4. Frequent manual human takeovers
    let takeover_ratio = (takeover_count as f64) / (sample_size as f64);
    if takeover_count >= 3 && takeover_ratio >= 0.20 {
        suggestions.push((
            takeover_count * 7,
            PromptSuggestion {
                id: "human_takeover".to_string(),
                kind: "prompt_gap".to_string(),
                title: "You are stepping in manually often".to_string(),
                detail: "Regenerate your prompt from your latest website or FAQ links so the bot can handle more questions automatically.".to_string(),
                topic: None,
                suggested_match_rule: None,
            },
        ));
    }

    suggestions.sort_by(|a, b| b.0.cmp(&a.0));
    let top_suggestions = suggestions
        .into_iter()
        .take(MAX_SUGGESTIONS)
        .map(|(_, s)| s)
        .collect();

    PromptHealthView {
        prompt_revision,
        sample_size,
        min_sample_size: MIN_SAMPLE_SIZE,
        score,
        resolution_rate,
        suggestions: top_suggestions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(outcome: ReplyOutcome, topic: Option<&str>) -> ClassificationRecord {
        ClassificationRecord {
            id: "id".to_string(),
            user_id: "u1".to_string(),
            channel_account_id: "a1".to_string(),
            prompt_revision: 1,
            outcome,
            topic: topic.map(str::to_string),
            deterministic_flag: None,
            created_at: "2027-01-01T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn hides_score_below_min_sample_size() {
        let records = vec![rec(ReplyOutcome::Resolved, None); 5];
        let health = compute_prompt_health(2, &records);
        assert_eq!(health.prompt_revision, 2);
        assert_eq!(health.sample_size, 5);
        assert_eq!(health.score, None);
        assert_eq!(health.resolution_rate, None);
    }

    #[test]
    fn computes_score_and_topic_suggestions() {
        let mut records = vec![rec(ReplyOutcome::Resolved, None); 7];
        records.push(rec(ReplyOutcome::UnansweredGap, Some("delivery_time")));
        records.push(rec(ReplyOutcome::UnansweredGap, Some("delivery time")));
        records.push(rec(ReplyOutcome::UnansweredGap, Some("delivery-time")));
        let health = compute_prompt_health(1, &records);
        assert_eq!(health.sample_size, 10);
        assert_eq!(health.score, Some(76)); // (7*1.0 + 3*0.2) / 10 = 76%
        assert_eq!(health.resolution_rate, Some(70));
        assert_eq!(health.suggestions.len(), 1);
        assert_eq!(health.suggestions[0].kind, "add_rule");
        assert_eq!(
            health.suggestions[0].topic.as_deref(),
            Some("delivery time")
        );
    }

    #[test]
    fn sanitize_topic_rejects_pii_and_urls() {
        assert_eq!(
            sanitize_topic("store_hours"),
            Some("store hours".to_string())
        );
        assert_eq!(sanitize_topic("john@example.com"), None);
        assert_eq!(sanitize_topic("+91 9876543210"), None);
        assert_eq!(sanitize_topic("https://example.com"), None);
    }
}
