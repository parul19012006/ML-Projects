.PHONY: test
test:
	cd projects/01_medvision_diagnosis && python -m pytest -q
	cd projects/02_scene_classification && python -m pytest -q
	cd projects/03_hinglish_sentiment && python -m pytest -q
