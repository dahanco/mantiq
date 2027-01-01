"""Windows shim for the Unix ``pwd`` module.

SearXNG's valkeydb.py does a top-level ``import pwd`` (and calls
``pwd.getpwuid(os.getuid())`` when a Valkey connection fails), which kills the
webapp import on Windows even when the limiter/Valkey are disabled.  This shim
(tools/searxng/start-searxng.bat puts this directory first on PYTHONPATH)
provides just enough: a namedtuple with pw_name/pw_uid, and os.getuid() == 0.
The real call site is never reached in our configuration (no valkey.url is set,
so valkeydb.initialize() returns before it), it only has to import cleanly.
"""
import collections
import getpass
import os

if not hasattr(os, "getuid"):
    os.getuid = lambda: 0  # noqa: E731

_Pw = collections.namedtuple(
    "_Pw", ["pw_name", "pw_passwd", "pw_uid", "pw_gid", "pw_gecos", "pw_dir", "pw_shell"])


def getpwuid(uid=0):
    return _Pw(getpass.getuser(), "x", uid, 0, "", os.path.expanduser("~"), "")
