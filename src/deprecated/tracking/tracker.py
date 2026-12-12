import supervision as sv
def main(detections, ):
    sv_detections = sv.Detections(
        xyxy=detections.box,
        
    )