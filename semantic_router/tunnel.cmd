@echo off
setlocal
if not defined MAGPIE_SSH_TARGET (
  echo Set MAGPIE_SSH_TARGET to a private OpenSSH host alias.
  exit /b 2
)
if not defined MAGPIE_REMOTE_DEPLOYED_PORT (
  echo Set MAGPIE_REMOTE_DEPLOYED_PORT to the deployment port on that host.
  exit /b 2
)
set "FORWARDS=-L 127.0.0.1:28120:127.0.0.1:%MAGPIE_REMOTE_DEPLOYED_PORT%"
if defined MAGPIE_REMOTE_VELA_PORT set "FORWARDS=%FORWARDS% -L 127.0.0.1:28114:127.0.0.1:%MAGPIE_REMOTE_VELA_PORT%"
if defined MAGPIE_REMOTE_V3_PORT set "FORWARDS=%FORWARDS% -L 127.0.0.1:28117:127.0.0.1:%MAGPIE_REMOTE_V3_PORT%"
if defined MAGPIE_REMOTE_INTENT_PORT set "FORWARDS=%FORWARDS% -L 127.0.0.1:28118:127.0.0.1:%MAGPIE_REMOTE_INTENT_PORT%"
echo Keep this window open for live inference. Press Ctrl+C to disconnect.
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=25 -o ServerAliveCountMax=3 %FORWARDS% "%MAGPIE_SSH_TARGET%"
