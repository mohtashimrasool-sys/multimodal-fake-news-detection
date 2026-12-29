# Backend

Follow ../README.md for local installation and model limitations. Start from this directory with the virtual environment active.

    python smoke_test.py
    python -m uvicorn main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/app/ for the interface or /docs for API details. Check model_loaded at /health.

PowerShell example with an existing account and a local image

    $base = "http://127.0.0.1:8000"
    $creds = Get-Credential -Message "Enter account email and password"
    $body = @{email=$creds.UserName;password=$creds.GetNetworkCredential().Password} | ConvertTo-Json
    $session = Invoke-RestMethod "$base/login" -Method Post -ContentType application/json -Body $body
    curl.exe "$base/predict" -H "Authorization: Bearer $($session.token)" -F "text=New park opens" -F "image=@sample.jpg"

GET /analytics?days=7 returns user-specific counts. Use days=0 for all records. Add the optional form field explain_result=true to request word masking and a Grad-CAM overlay.

POST /predict returns the six class scores, top class, confidence, text_truncated and history_saved. GET /history?limit=10 returns the most recent items. Use next_before as the before query parameter to fetch older items. Both history routes require the same bearer token.
