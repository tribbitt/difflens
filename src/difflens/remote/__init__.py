"""Remote SSH transport, GPU lease management, and remote worker package."""

from difflens.remote.hosts_config import (
    get_host_config,
    list_ssh_hosts,
    save_host_config,
)
from difflens.remote.leases import (
    Lease,
    LeaseConflictError,
    acquire_lease,
    list_active_leases,
    release_lease,
)
from difflens.remote.ssh import (
    RemoteWorkerError,
    browse_remote_dir,
    doctor_host,
    probe_remote_checkpoint,
    probe_remote_gpus,
    run_remote_diff_job,
    run_ssh_command,
)

__all__ = [
    "Lease",
    "LeaseConflictError",
    "RemoteWorkerError",
    "acquire_lease",
    "browse_remote_dir",
    "doctor_host",
    "get_host_config",
    "list_active_leases",
    "list_ssh_hosts",
    "probe_remote_checkpoint",
    "probe_remote_gpus",
    "release_lease",
    "run_remote_diff_job",
    "run_ssh_command",
    "save_host_config",
]
