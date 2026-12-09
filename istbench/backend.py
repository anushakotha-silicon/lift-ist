"""Explicit structural diagnostic boundary: mock only, no physical scan access."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Request:
    device: str
    domain: str
    reason: str
    pattern_group: str

class MockBackend:
    def __init__(self, fail_domains=()):
        self.fail_domains = set(fail_domains)
    def execute(self, request):
        # Deliberately distinguish modeled results from silicon observations.
        return {"device":request.device,"domain":request.domain,
                "pattern_group":request.pattern_group,"reason":request.reason,
                "status":"mock_fail" if request.domain in self.fail_domains else "mock_pass",
                "physical_test":False}

def requests_for(device,domain,reason):
    groups = {"compute":["transition","stuck_at"],"vector":["transition","stuck_at"],
              "memory":["mbist"],"interconnect":["interconnect"]}
    return [Request(device,domain,reason,g) for g in groups[domain]]
