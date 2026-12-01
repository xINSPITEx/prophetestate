# ProphetEstate – run
pip install -r requirements.txt
python ml/train.py            # (artifacts/ already included) retrain optional
python -m uvicorn backend.main:app --port 8000
# open http://localhost:8000
