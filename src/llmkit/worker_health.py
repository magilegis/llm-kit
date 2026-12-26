# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in, expiring health for the two private GPU routes; no provider actions."""
from dataclasses import replace
import json
from pathlib import Path
import time


def gate_worker(endpoint):
    spec = endpoint.metadata.get('worker_health')
    if spec is None:
        return endpoint
    healthy = False
    expires = None
    try:
        value = json.loads(Path(spec['path']).read_text())['endpoints'][endpoint.id]
        observed, expires = float(value['observed_at']), float(value['expires_at'])
        healthy = (value['healthy'] is True
                   and value['worker_id'] == spec['worker_id']
                   and value['model_revision'] == spec['model_revision']
                   and value['model_id'] == endpoint.default_model
                   and observed <= time.time() < expires
                   and 0 < expires - observed <= 60)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return replace(endpoint, available=endpoint.available and healthy,
                   metadata={**endpoint.metadata, 'upstream_health_expires_at': expires,
                             'upstream_health_valid': healthy})
