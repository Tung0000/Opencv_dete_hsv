import cv2
import numpy as np

Lower_Onage=(30,120,0)
Upper_Orange=(180,255,255)

cap=cv2.VideoCapture(0)

while True:
  check ,frame =cap.read()
  if not check : break
  frame=cv2.resize(frame,(320,240))
  img_hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
  mask=cv2.inRange(img_hsv,Lower_Onage,Upper_Orange)
  result=cv2.bitwise_and(frame , frame , mask=mask)
  mask_chanel_3=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
  stack=np.hstack([frame,mask_chanel_3,result])
  cv2.imshow("Output",stack)

  if cv2.waitKey(1) & 0xFF == ord('q'):
    break

cap.release()
cv2.destroyAllWindows()

