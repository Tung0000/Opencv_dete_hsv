import cv2
import numpy as np


def empty(a):
    pass

cap = cv2.VideoCapture(0)

Lower_Orange=(40,120,150)
Upper_Orange=(119,255,255)

cv2.namedWindow("Adjust")

# HSV Trackbars
cv2.createTrackbar("Blur", "Adjust", 7, 31, empty)  
cv2.createTrackbar("Kernel", "Adjust", 9, 31, empty) # Morph kernel k
cv2.createTrackbar("Open", "Adjust", 3, 10, empty) 
cv2.createTrackbar("Close", "Adjust", 3, 10, empty)
cv2.createTrackbar("Dilate",   "Adjust", 2,  20, empty) # เพิ่ม Dilate Trackbar
cv2.createTrackbar("Erode",    "Adjust", 0,  10, empty) # เพิ่ม Erode Trackbar
cv2.createTrackbar("Min area", "Adjust", 100, 10000, empty)

# Edge Trackbars
cv2.createTrackbar("Threshold1", "Adjust", 50, 255, empty)
cv2.createTrackbar("Threshold2", "Adjust", 150, 255, empty)
cv2.createTrackbar("Edge area", "Adjust", 3000, 30000, empty) 

while True:
    check ,frame =cap.read()
    if not check : 
        break

    frame = cv2.resize(frame,(426, 240))

    # ------------------ 🌟 ดึงค่าและปรับค่า Trackbar ทั้งหมด 🌟 ------------------
    
    # ดึงค่าทั้งหมด
    t1 = cv2.getTrackbarPos("Threshold1","Adjust")
    t2 = cv2.getTrackbarPos("Threshold2","Adjust")
    edge_area = cv2.getTrackbarPos("Edge area","Adjust")
    
    blur_k = cv2.getTrackbarPos("Blur","Adjust")
    kernel_size = cv2.getTrackbarPos("Kernel","Adjust")
    
    Open_iter = cv2.getTrackbarPos("Open","Adjust")
    Close_iter = cv2.getTrackbarPos("Close","Adjust")
    min_area = cv2.getTrackbarPos("Min area","Adjust")
    erode_val  = cv2.getTrackbarPos("Erode",  "Adjust")
    dilate_val = cv2.getTrackbarPos("Dilate", "Adjust")
    
    # 🚨 แก้ไข: บังคับให้ Blur และ Kernel เป็นเลขคี่และไม่น้อยกว่า 1
    blur_k = max(1, blur_k if blur_k % 2 == 1 else blur_k + 1)
    kernel_size = max(1, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)


    # ------------------ EDGE DETECTION ------------------
    gray_img=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    # ใช้ blur_k ที่ถูกปรับแล้ว
    blure=cv2.GaussianBlur(gray_img,(blur_k,blur_k),0) 
    edges=cv2.Canny(blure,t1,t2)
    # Note: เราไม่ใช้ Dilate/Erode กับ Canny Output ในโค้ดนี้ (ตามที่เคยคุยกัน)
    
    # ------------------ HSV TRACKING ------------------
    # ใช้ kernel_size ที่ถูกปรับแล้ว
    kernel_hsv=np.ones((kernel_size,kernel_size),np.uint8)
    
    # 1. Blur and Convert to HSV
    blurred=cv2.GaussianBlur(frame,(blur_k,blur_k),0)
    hsv=cv2.cvtColor(blurred,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,Lower_Orange,Upper_Orange)
    
    # 2. Morphological Operations (Open/Close)
    if Open_iter > 0:
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel_hsv,iterations=Open_iter)
    if Close_iter > 0:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel_hsv,iterations=Close_iter)
    
    # 3. Erode/Dilate (แยกจาก Open/Close เพื่อการควบคุมที่ละเอียด)
    if erode_val > 0:
        mask=cv2.erode(mask,kernel_hsv,iterations=erode_val)
    if dilate_val > 0:
        mask = cv2.dilate(mask, kernel_hsv, iterations=dilate_val)


    # ------------------ Contour Finding (สำหรับ HSV) ------------------
    contours_img_hsv=frame.copy()
    contours_hsv, _ =cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    
    filtered_hsv_count = 0
    for c in contours_hsv:
        area=cv2.contourArea(c)
        if area>min_area:
            x,y,w,h=cv2.boundingRect(c)
            cv2.rectangle(contours_img_hsv,(x,y),(x+w,y+h),(0,255,0),2)
            filtered_hsv_count += 1
            
    cv2.putText(contours_img_hsv,f"HSV Area>{min_area} | Contours={filtered_hsv_count}",
                 (10,25) ,cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2)
                
    # ------------------ STACK OUTPUT ------------------
    edge_display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR) 
    hsv_mask_to_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) 
    combined=np.hstack([frame,edge_display,hsv_mask_to_display,contours_img_hsv])


# ------------------ STACK OUTPUT ------------------
    cv2.putText(combined, "Original | Edge | HSV Mask | HSV Contour" ,
                 (10, 230) , cv2.FONT_HERSHEY_SIMPLEX, 0.5,(255,255,255),2)
    
    cv2.imshow("Adjust",combined) 
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()