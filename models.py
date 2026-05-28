from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class ProcessingActivity:
    involves_personal_data:      bool = False
    is_fully_anonymized:         bool = False
    data_subject_age:            Optional[int] = None
    is_iss_service:              bool = False
    has_privacy_notice:          bool = False
    purpose:                     str = ""
    purpose_matches_collection:  bool = True
    data_minimized:              bool = False
    has_retention_policy:        bool = False
    has_security_measures:       bool = False
    has_accountability_docs:     bool = False
    legal_basis:                 str = ""
    consent_freely_given:        bool = False
    consent_specific:            bool = False
    consent_unambiguous:         bool = False
    consent_informed:            bool = False
    consent_withdrawable:        bool = True
    is_employment_context:       bool = False
    involves_special_categories: bool = False
    special_category_type:       Optional[str] = None
    explicit_consent_given:      bool = False
    privacy_by_design:           bool = False
    has_ropa:                    bool = False
    dpia_required:               bool = False
    dpia_completed:              bool = False
    dpo_required:                bool = False
    dpo_appointed:               bool = False
    involves_processors:         bool = False
    has_dpa_agreements:          bool = False
    has_breach_procedure:        bool = False

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


@dataclass
class AuditEntry:
    node_id:  str
    question: str
    answer:   str | bool


@dataclass
class LegalExplanation:
    node_id:  str
    text:     str
    articles: list[str]
    sources:  list[str]
    source_confidences: list[float] = field(default_factory=list)


@dataclass
class ComplianceResult:
    result:       Literal["ALLOWED", "NOT_ALLOWED", "ALLOWED_WITH_SAFEGUARDS"]
    reason:       str
    articles:     list[str]
    audit_trail:  list[AuditEntry]  = field(default_factory=list)
    explanations: list[LegalExplanation] = field(default_factory=list)
    report_id:    str = ""


@dataclass
class ComplianceSummary:
    """Unified summary of compliance assessment across all requirements."""
    overall_result: Literal["ALLOWED", "NOT_ALLOWED", "ALLOWED_WITH_SAFEGUARDS"]
    
    # Compliance dimensions
    compliant_areas: list[str] = field(default_factory=list)  # What's satisfied
    non_compliant_areas: list[str] = field(default_factory=list)  # What's violated
    conditional_areas: list[str] = field(default_factory=list)  # With safeguards
    
    # Risk assessment
    critical_gaps: list[str] = field(default_factory=list)  # Critical missing controls
    recommended_actions: list[str] = field(default_factory=list)  # Steps to improve
    
    # Supporting details
    primary_articles: list[str] = field(default_factory=list)  # Key articles
    processing_activities: list[str] = field(default_factory=list)  # Activities assessed
    
    # Metadata
    assessment_depth: str = "basic"  # "basic", "standard", "comprehensive"
    confidence_level: float = 0.0  # 0-1 confidence in assessment
    generated_explanation: str = ""  # Executive summary text
