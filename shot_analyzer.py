import cv2
import mediapipe as mp
import os
import uuid
from .utils import calculate_angle, classify_shot, get_posture_feedback

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils # Essential for skeletal structure visibility

def analyze_cricket_shot(video_path):
    output_filename = f"processed_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join("outputs", output_filename)
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    angles = []
    all_feedback = set()

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
                
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            
            if results.pose_landmarks:
                # DRAW SKELETON: This makes the structure visible to the user
                mp_drawing.draw_landmarks(
                    frame, 
                    results.pose_landmarks, 
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=1)
                )

                lm = results.pose_landmarks.landmark
                # Biometric extraction
                shoulder = [lm[11].x, lm[11].y]
                elbow = [lm[13].x, lm[13].y]
                wrist = [lm[15].x, lm[15].y]
                
                ang = calculate_angle(shoulder, elbow, wrist)
                angles.append(ang)
                
                # Capture technical deviations for feedback
                frame_feedback = get_posture_feedback(lm)
                for item in frame_feedback:
                    all_feedback.add(item)
                
            out.write(frame)
            
    cap.release()
    out.release()
    
    avg_angle = sum(angles) / len(angles) if angles else 0
    return {
        "shot_type": classify_shot({"average_elbow_angle": avg_angle}),
        "metrics": {
            "average_elbow_angle": round(avg_angle, 2),
            "total_frames_analyzed": len(angles),
            "corrections": list(all_feedback)
        },
        "video_url": f"outputs/{output_filename}"
    }