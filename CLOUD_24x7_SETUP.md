# 24/7 Cloud Automation Guide (Phone & PC Dono Band Hon Tab Bhi Auto Upload!)

Aapke paas **2 cloud options** hain:

---

## Option 1: GitHub Actions (100% FREE — Koi VPS Bill Nahi!) ⭐ Recommended

Workflow file: `.github/workflows/auto_anime.yml`
Har **3 ghante** me automatically chalega (daily max `5` videos, `Asia/Kolkata` timezone), chahe aapka **phone aur PC dono band hon!**

### Bas 1 Baar Ye 3 Encrypted Secrets GitHub Me Add Karein:
1. Apna repo kholein: **https://github.com/db2744258-code/AutoAnimeStudio/settings/secrets/actions**
2. Click **`New repository secret`** aur ye **3 secrets** add karein:
   - **`GEMINI_API_KEY`** → apni Google AI Studio API key
   - **`YOUTUBE_CLIENT_SECRETS_JSON`** → `D:\AutoAnimeStudio\client_secrets.json` file ka poora text copy-paste
   - **`YOUTUBE_TOKEN_JSON`** → `D:\AutoAnimeStudio\token.json` file ka poora text copy-paste
3. Repo ke **Actions** tab me jayein → **`AutoAnimeStudio 24x7 Cloud Automation`** → **`Enable workflow`** *(agar disabled dikhe)*.
4. Test karne ke liye **`Run workflow`** button dabayein (pehle `dry_run: true` karke test kar lein, phir `dry_run: false`!).

> **Note:** GitHub Actions Secrets encrypted hote hain — koi aur unhe dekh nahi sakta. Har successful upload ke baad `history.json` repo me auto update ho jata hai taaki duplicate video kabhi na bane.

---

## Option 2: Koi Bhi Linux VPS (Oracle Cloud Free Tier / Contabo / DigitalOcean)

VPS par Docker install hone ke baad:
```bash
git clone https://github.com/db2744258-code/AutoAnimeStudio.git
cd AutoAnimeStudio
# .env, client_secrets.json aur token.json upload karein (scp se)
docker compose up -d --build
docker compose logs -f
```
`restart: unless-stopped` ki wajah se VPS restart hone par bhi **24/7 auto** chalta rahega!
