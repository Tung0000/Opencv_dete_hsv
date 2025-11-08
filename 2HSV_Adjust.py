import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# 🌟 แก้ไขจุดที่ 1: ตั้งค่าความละเอียดของกล้องแทนการใช้ cv2.resize() ที่ผิดรูปแบบ
cv2.namedWindow("HSV")

def empty(a):
    pass

# H (Hue): ปรับจูนสีหลัก (ใช้ชื่อสั้นลงเพื่อลดข้อผิดพลาด)
cv2.createTrackbar("H_L","HSV", 0, 179 ,empty) # ชื่อหน้าต่างคือ "HSV"
cv2.createTrackbar("H_U","HSV", 179, 179 ,empty)
# S (Saturation): ปรับความเข้มของสี
cv2.createTrackbar("S_L","HSV", 0, 255 ,empty)
cv2.createTrackbar("S_U","HSV", 255, 255 ,empty)
# V (Value): ปรับความสว่างของสี
cv2.createTrackbar("V_L","HSV", 0, 255,empty)
cv2.createTrackbar("V_U","HSV", 255, 255 ,empty)


while True:
    check , frame =cap.read()
    if not check : 
        break
    frame = cv2.resize(frame, (320, 240))
    
    # 🌟 แก้ไขจุดที่ 2: ใช้ชื่อ Trackbar ให้ตรงกับตอนสร้าง
    # HUE TrackBar
    h_L = cv2.getTrackbarPos("H_L","HSV")
    h_UPPER = cv2.getTrackbarPos("H_U","HSV")
    # Saturation TrackBar
    s_L = cv2.getTrackbarPos("S_L","HSV")
    s_UPPER = cv2.getTrackbarPos("S_U","HSV")
    # Value TrackBarq
    v_L = cv2.getTrackbarPos("V_L","HSV")
    v_UPPER = cv2.getTrackbarPos("V_U","HSV")

    img_hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    lower=np.array([h_L,s_L,v_L])
    upper=np.array([h_UPPER,s_UPPER,v_UPPER])
    
    # การ Masking เพื่อให้เห็นเฉพาะสีที่เลือก
    mask_hsv=cv2.inRange(img_hsv,lower,upper)
    # แสดงเฉพาะส่วนที่ Masking ตรงกับภาพต้นฉบับ
    result=cv2.bitwise_and(frame, frame, mask=mask_hsv)
    
    # เตรียมภาพสำหรับ hstack
    # Mask ต้องแปลงจาก GRAY เป็น BGR ก่อน เพื่อให้มี 3 Channels เทียบเท่า img_hsv และ result
    mask=cv2.cvtColor(mask_hsv,cv2.COLOR_GRAY2BGR) 
    
    # รวมภาพทั้ง 3 เข้าด้วยกัน (HSV, Mask, Result)
    stack=np.hstack([frame, mask, result])
    cv2.imshow("Stack",stack)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
# 🌟 แก้ไขจุดที่ 3: เพิ่มวงเล็บ ()
cv2.destroyAllWindows() 
print("จบการทำงาน")