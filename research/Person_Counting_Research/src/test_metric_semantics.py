"""Regression checks for the observed pretrained-class/JSON-ID counting bug."""
from run_detector import group_person_predictions,match_detections

raw=[{'image_id':'coco_000000000012','category_id':1,'score':.25,'bbox':[10,10,20,20]},
     {'image_id':'coco_000000000012','category_id':2,'score':.99,'bbox':[40,40,20,20]},
     {'image_id':'coco_000000000012','category_id':1,'score':.249,'bbox':[70,70,20,20]}]
people=group_person_predictions(raw,.25)
assert len(people[12])==1,'Other object classes or below-threshold boxes must not be counted as people.'
assert match_detections(people[12],[{'xywh':[10,10,20,20]}])==(1,0,0)
assert match_detections([],[])==(0,0,0)
assert match_detections(people[12],[])==(0,1,0)
print('PASS: person JSON category ID, threshold boundary, class exclusion, TP/FP/FN and empty scene.')
