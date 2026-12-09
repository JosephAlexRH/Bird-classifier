param(
    [ValidatePattern('^[a-zA-Z0-9.-]+$')][string]$PiAddress = '',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$PiUser = 'jrussell',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$DeploymentId = 'feeder-test'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'pi_address.ps1')
$PiAddress = Resolve-PiAddress $PiAddress   # -PiAddress wins, else birdhub.local, else the fallback IP
$ProjectDir = Split-Path -Parent $PSScriptRoot
$Target = "${PiUser}@${PiAddress}"
$Stamp = Get-Date -Format 'yyyyMMddTHHmmss'
Write-Host 'Backing up Pi server code, then copying the tested collection update. Models and images are kept.'
Write-Host "Pi code backup: ~/birdserver/server-backup-$Stamp"
& ssh $Target "mkdir -p ~/birdserver/deploy ~/birdserver/scripts && cp -a ~/birdserver/server ~/birdserver/server-backup-$Stamp"
if ($LASTEXITCODE -ne 0) { throw 'Pi backup failed; update stopped.' }
# Copy every server module so the Pi never runs a stale import (a hand-kept list missed 7 of them).
$Sources = @(Get-ChildItem -Path (Join-Path $ProjectDir 'server') -Filter '*.py' -File | ForEach-Object { $_.FullName })
if ($Sources.Count -eq 0) { throw 'No server modules found; update stopped.' }
& scp @Sources "${Target}:birdserver/server/"
if ($LASTEXITCODE -ne 0) { throw 'Server transfer failed; collection service has not been restarted.' }
# Service and field-mode installers, plus the USB drive setup scripts (FAT32 or exFAT) so a
# new drive or a remount can be set up on the Pi without a git checkout.
$DeployScripts = @('enable_pi_collection.sh', 'pi_hotspot.sh', 'birdhub_mode.sh',
                   'adopt_usb_storage.sh', 'enable_pi_usb_backup.sh', 'migrate_pi_captures_to_usb.sh') |
    ForEach-Object { Join-Path $PSScriptRoot $_ }
& scp @DeployScripts "${Target}:birdserver/deploy/"
if ($LASTEXITCODE -ne 0) { throw 'Installer transfer failed; service has not been restarted.' }
# check_captures.py: power-cut damage scan. backup_pi_usb.py: drive check the USB scripts call.
# exposure_by_hour.py: brightness by hour, to set the cameras' darkness gate.
& scp (Join-Path $ProjectDir 'scripts/check_captures.py') (Join-Path $ProjectDir 'scripts/backup_pi_usb.py') (Join-Path $ProjectDir 'scripts/exposure_by_hour.py') (Join-Path $ProjectDir 'scripts/prune_dark_frames.py') "${Target}:birdserver/scripts/"
if ($LASTEXITCODE -ne 0) { throw 'Script transfer failed; service has not been restarted.' }
Write-Host 'Enabling collection through SSH. Enter your Pi sudo password if requested.'
& ssh -t $Target "cd ~/birdserver && sudo bash deploy/enable_pi_collection.sh $DeploymentId"
if ($LASTEXITCODE -ne 0) { throw 'Pi service update failed. Check journalctl -u birdhub -n 40 --no-pager on the Pi.' }
Write-Host "Pi dashboard: http://${PiAddress}:5000"
Write-Host "Laptop: python server/laptop_test_server.py --pi-url http://${PiAddress}:5000 --no-advertise"
