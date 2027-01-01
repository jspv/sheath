"""Data-integration agent harness."""

from .api import (Sheath, Result, ToolFactory, check_profile, diff_profile, lock_profile,
                  solve, tool_factory)
from .config import FetchConfig, SandboxConfig, ScreenConfig, SheathConfig
from .handles import Handle, HandleStore
from .input_trees import InputTree
from .lock import DriftReport, Lock, LockError, SheathDriftWarning
from .paths import PathEscapesRootError, safe_path
from .publish import OnPublish, PublishedFile, PublishError
from .container_runtime import (PreflightReport, SandboxImageError, SandboxImageMissing,
                                sandbox_preflight)
from .sandbox import (ExecResult, LocalSubprocessSandbox, NoSandboxIsolationWarning,
                      SandboxExecutor, SandboxQuarantinedError,
                      SandboxRuntimeUnavailable)
from .sandbox_container import ContainerSandbox
from .screen import ContentScreen, ScreenUnavailable, Verdict
from .screen_judge import JudgeScreen
from .session import Session
from .conversation import Conversation
from .manager import SessionManager
from .behaviors import Behaviors
from .prompts import FRAGMENTS, Fragment, Override, PromptOverrides
from .profiles import Profile, ProfileError, load_profile
from .profile_tests import CaseResult, ProfileTestReport, atest_profile, test_profile
from .subagents import SpawnPolicy, SubagentSpec
from .status import StatusBus, StatusEvent, report_progress
from .tools.registry import build_tools
from .trust import ToolTrust

__version__ = "0.7.0"

__all__ = [
    "Sheath", "Result", "solve", "ToolFactory", "tool_factory",
    "FetchConfig", "SheathConfig", "SandboxConfig", "ScreenConfig",
    "ContentScreen", "JudgeScreen", "ScreenUnavailable", "ToolTrust", "Verdict",
    "Handle", "HandleStore", "InputTree",
    "PathEscapesRootError", "safe_path",
    "OnPublish", "PublishedFile", "PublishError",
    "ExecResult", "LocalSubprocessSandbox", "SandboxExecutor", "SandboxQuarantinedError",
    "SandboxRuntimeUnavailable",
    "NoSandboxIsolationWarning",
    "PreflightReport", "SandboxImageError", "SandboxImageMissing", "sandbox_preflight",
    "ContainerSandbox",
    "Session", "SubagentSpec", "SpawnPolicy",
    "Behaviors", "PromptOverrides", "Override", "Fragment", "FRAGMENTS",
    "Profile", "ProfileError", "load_profile", "lock_profile", "check_profile", "diff_profile",
    "test_profile", "atest_profile", "ProfileTestReport", "CaseResult",
    "Lock", "LockError", "DriftReport", "SheathDriftWarning",
    "Conversation", "SessionManager",
    "StatusBus", "StatusEvent", "report_progress",
    "build_tools",
]
