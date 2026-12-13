from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ScopeRef(BaseModel):
    scope_id: str = Field(description="Exact scope_id from case_scopes (e.g., scope_110)")


class AllocationItem(BaseModel):
    ad_variant_id: str = Field(description="Exact ad_id being funded (e.g., ad_12)")
    scope: ScopeRef
    allocation_usd: float = Field(description="Allocated budget in USD for this ad and scope")


class PrimaryMetricDetail(BaseModel):
    name: str = Field(description="Primary objective metric name (e.g., cost_per_outcome)")
    value: Optional[float] = Field(description="Calculated value at cutoff, or null if pending/unavailable")
    unit: str = Field(description="Unit of measurement (e.g., USD, percent, count)")
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetricDetail(BaseModel):
    name: str = Field(description="Secondary metric name (e.g., seven_day_uninstall_rate)")
    value: Optional[float] = Field(description="Calculated percentage/value at cutoff, or null if pending/unavailable")
    unit: str = Field(description="Unit of measurement (e.g., percent)")
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: str = Field(description="Comparison operator from request (e.g., <=, <, >=, >)")
    limit: float = Field(description="Limit threshold from secondary_limit_pct")
    meets_limit: Optional[bool] = Field(description="true if within limit, false if violated, null if pending/unavailable")


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetricDetail
    secondary: SecondaryMetricDetail


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = Field(description="Target ad_id to edit, or null for a brand-new creative idea")
    element: str = Field(description="Creative element (e.g., video opening, headline, CTA, image)")
    reference: Optional[str] = Field(default=None, description="Exact timestamp (e.g., 00:03-00:04), copy line, or visual detail")
    proposed_change: str = Field(description="Specific actionable creative edit or brief")
    reason: Optional[str] = Field(default=None, description="Why this change helps based on evidence")
    source_id: Optional[str] = Field(default=None, description="Supporting record ID (e.g., video-segment_02, ad_13)")


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = Field(description="Existing comparison_id if analyzed, or null if proposed")
    arms: List[str] = Field(description="List of arm IDs or short variant names compared")
    varied: List[str] = Field(description="List of elements that differ between arms")
    held_fixed: List[str] = Field(description="List of elements held constant across arms")
    finding: Optional[str] = Field(default=None, description="Required when status='analyzed': primary/secondary outcomes per arm")
    decision_rule: Optional[str] = Field(default=None, description="Required when status='proposed': metric threshold that triggers switching")
    estimated_cost_usd: Optional[float] = Field(default=None, description="Total test cost if test prices are given in request")
    available_for_test_usd: Optional[float] = Field(default=None, description="Budget remaining after rollout allocations")
    fits_budget: Optional[bool] = Field(default=None, description="Whether estimated_cost_usd <= available_for_test_usd")
    fits_deadline: Optional[bool] = Field(default=None, description="Whether test delivery + reporting settles before deadline")


class EvidenceRefItem(BaseModel):
    source_id: str = Field(description="Exact ID from database records (e.g., case_01, ab-test_01, outcome-report_02, delivery_04)")
    detail: str = Field(description="Concise fact supported by this record")


class CampaignPlan(BaseModel):
    allocations_json: List[AllocationItem]
    unallocated_budget_usd: float = Field(description="Exact request budget_usd minus sum of allocation_usd")
    decision_metrics_json: List[DecisionMetricItem]
    creative_recommendations_json: List[CreativeRecommendationItem]
    comparisons_json: List[ComparisonItem]
    evidence_refs_json: List[EvidenceRefItem]
    rationale: str = Field(description="Concise explanation tying allocations, limits, pending data, and next steps together")