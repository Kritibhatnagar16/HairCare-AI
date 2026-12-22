# HairCare AI (prototype)

Close-up scalp analysis with upload or camera, private history, PDF reports and a questionnaire summary.

**Model limits:** trained on 319 images. Flakes, scaling and oiliness are not reliable yet, so the app reports them as inconclusive. Not a medical device.

## Run locally (Python 3.11)

    py -m pip install -r requirements.txt
    py test_app.py
    py haircare_site.py

Open http://127.0.0.1:5001. The app needs `models/scalp_closeup.keras`, `models/scalp_closeup.json` and `Predict Hair Fall.csv`.

## Admin page
Register your admin account first, then in PowerShell run `$env:HC_ADMIN="yourname"`, restart, log in and open `/admin`.

## Deploy
Use a server with HTTPS (browsers require it for the camera away from localhost) and persistent storage for `instance/`.

    $env:HC_HTTPS="1"
    waitress-serve --listen=127.0.0.1:8000 haircare_site:app

Put an HTTPS reverse proxy in front of port 8000. Copy the model files to the server.

## Before real users
Add login rate limiting, backups, a privacy policy, a licence review and medical review of all text.
Credit datasets: Scalp Data by BuyumeDatasets2 (check the licence on its Roboflow page).
