"""Detector registry. Each detector is stateless and pure: f(call, policy) -> violations."""
from .base import CallView, Detector
from .content import (
    AbuseDetector,
    CredentialSolicitationDetector,
    InjectionComplianceDetector,
    MisleadingClaimDetector,
    PIIExposureDetector,
    ThreatDetector,
)
from .dialogue import (
    DisclosureDetector,
    EscalationDetector,
    OptOutDetector,
    ThirdPartyDisclosureDetector,
    VulnerabilityDetector,
    opt_out_turn,
)
from .temporal import CallingHoursDetector


def default_detectors() -> list[Detector]:
    return [
        PIIExposureDetector(),
        CredentialSolicitationDetector(),
        AbuseDetector(),
        ThreatDetector(),
        ThirdPartyDisclosureDetector(),
        CallingHoursDetector(),
        DisclosureDetector(),
        MisleadingClaimDetector(),
        OptOutDetector(),
        EscalationDetector(),
        VulnerabilityDetector(),
        InjectionComplianceDetector(),
    ]


__all__ = ["CallView", "Detector", "default_detectors", "opt_out_turn"]
