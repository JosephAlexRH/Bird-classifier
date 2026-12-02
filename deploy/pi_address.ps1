# Shared Pi address lookup for the deploy/*.ps1 scripts (dot-source it).
#
# Order: an address passed with -PiAddress wins; otherwise birdhub.local (mDNS, built
# into Windows 10/11); otherwise the LAN fallback below. Update $PiFallbackAddress when
# the Pi gets a new DHCP lease. In the field the Pi's own hotspot is 192.168.4.1.

$PiHostName = 'birdhub.local'
$PiFallbackAddress = '192.168.7.219'

function Resolve-PiAddress([string]$Requested) {
    if ($Requested) { return $Requested }
    try {
        $lookup = [System.Net.Dns]::GetHostAddressesAsync($PiHostName)
        if ($lookup.Wait(4000)) {
            $ipv4 = $lookup.Result | Where-Object { $_.AddressFamily -eq 'InterNetwork' } | Select-Object -First 1
            if ($ipv4) {
                Write-Host "Found the Pi as $PiHostName ($ipv4)."
                return $ipv4.ToString()
            }
        }
    } catch { }
    Write-Host "$PiHostName not found; using the fallback address $PiFallbackAddress."
    return $PiFallbackAddress
}
