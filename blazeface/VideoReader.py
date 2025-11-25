import cv2
import numpy as np

class VideoReader:
    def __init__(self, verbose=True):
        self.verbose = verbose

    def read_frames(self, path, num_frames):
        v_cap = cv2.VideoCapture(path)
        v_len = int(v_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        
        for i in range(num_frames):
            success = v_cap.grab()
            if i % max(1, v_len // num_frames) == 0:
                success, frame = v_cap.retrieve()
            else:
                continue
            if not success:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        v_cap.release()
        return frames

class FaceExtractor:
    def __init__(self, facedet=None, video_read_fn=None):
        self.facedet = facedet
        self.video_read_fn = video_read_fn
        
    def process_image(self, img):
        # Return dummy face data for testing
        return {'faces': [img]}
        
    def process_video(self, video_path):
        # Return dummy video data for testing  
        frames = self.video_read_fn(video_path) if self.video_read_fn else []
        return [{'faces': [frame]} for frame in frames] if frames else []