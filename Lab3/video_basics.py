import cv2
import time
cam = cv2.VideoCapture(0)

frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

time.sleep(2)

while True:
    ret, frame = cam.read()
    if not ret:
        print("Error in retrieving frame from camera. Exiting...")
        break
    if(frame.shape[0]>0 and frame.shape[1]>0):
        cv2.imshow('Video', frame)
    else:
        print("Error: Frame has invalid dimensions. Exiting...")

    if cv2.waitKey(1)== ord('q'):
        break
cam.release()
cv2.destroyAllWindows()
