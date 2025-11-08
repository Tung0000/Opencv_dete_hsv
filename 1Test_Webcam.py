import cv2
cap=cv2.VideoCapture(0)

if not cap.isOpened():
  raise RuntimeError("เปิดกล้องไม่ได้")
else:
  print("เปิดกล้องสำเร็จ")


while True:
  check,frame=cap.read()
  if not check:break
  cv2.imshow("เปิดกล้อง",frame)
  if cv2.waitKey(1) &0xFF==ord("q"):
    break

print('จบการทำงาน')
cap.release()
cv2.destroyAllWindows()