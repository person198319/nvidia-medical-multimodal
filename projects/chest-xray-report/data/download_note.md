# OpenI Dataset Download

## Source
Indiana University Chest X-Ray Collection (OpenI)
- URL: https://openi.nlm.nih.gov/faq#collection
- Direct: https://academictorrents.com/details/5a3a439df24931f410fac269b87b050203d9467d

## Files needed

| File | Size | Purpose |
|------|------|---------|
| `ecgen-radiology.xml` | ~8 MB | Reports + MeSH labels (all cases) |
| `NLMCXR_png.tgz` | ~3.5 GB | PNG images (3,955 frontal + lateral) |

## Download steps

```bash
# 1. Create raw dir
mkdir -p E:/claude/nvidia-medical-stack/data/openi/raw
mkdir -p E:/claude/nvidia-medical-stack/data/openi/images

# 2. Download XML (reports + labels)
#    From: https://openi.nlm.nih.gov/imgs/collections/NLMCXR_xml.tgz
#    Extract ecgen-radiology.xml to data/openi/raw/

# 3. Download images (optional for Phase 1 label parsing, required for Phase 2)
#    From: https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
#    Extract all PNGs to data/openi/images/
```

## Dataset stats (after parsing)
- Total cases: ~3,955
- Frontal views: ~3,955
- Lateral views: ~3,955 (paired)
- Reports with MeSH labels: ~3,955
- Positive findings: ~2,600 (~66%)
- No Finding: ~1,300 (~34%)
