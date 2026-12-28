param([string]$BaseUrl = "http://127.0.0.1:8000")
$ErrorActionPreference = 'Stop'
for ($attempt = 1; $attempt -le 30; $attempt++) {
    try {
        Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 3 | Format-List
        break
    } catch {
        if ($attempt -eq 30 -or $_.Exception.Response) { throw }
        Start-Sleep -Seconds 1
    }
}
$body = @{
    engine_id = 7
    history = @(
        @{
            cycle = 1
            settings = @(0.0, 0.0, 100.0)
            sensors = @(518.67, 642, 1590, 1400, 14.62, 21.61, 554, 2388, 9050, 1.3,
                        47.5, 521, 2388, 8139, 8.42, 0.03, 392, 2388, 100, 39, 23.4)
        }
    )
}
Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 5) | ConvertTo-Json
$body.history[0].cycle = 2
try {
    Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 5)
    throw 'Expected a missing-history error'
} catch {
    if ([int]$_.Exception.Response.StatusCode -ne 422) { throw }
    Write-Output 'HTTP 422 as expected: cycle 1 is missing.'
}
