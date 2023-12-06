import numpy as np
import cv2
import time


threshold = 200
# video_path = "driving_test.mp4"
# video_path = "traffic_light.png"
video_path = 3

category = "video"

width = 480
height = 320

kernel_size = 3




def GrayScale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)



def Binary(image, mode=None):

    frame = image.copy()

    threshold_mode = [
        cv2.THRESH_BINARY,
        cv2.THRESH_BINARY_INV,
        cv2.THRESH_TRUNC,
        cv2.THRESH_TOZERO,
        cv2.THRESH_TOZERO_INV,
        cv2.THRESH_MASK,

        # 아래 두개는 단일 이미지에서만 가능
        cv2.THRESH_OTSU,
        cv2.THRESH_TRIANGLE
    ]

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 설정 임곗값, 결과 이미지 = (입력이미지, 입곗값, 최댓값, 임계값 형식)
    _, binary =  cv2.threshold(frame, 127, 255, cv2.THRESH_BINARY)

    _, gray_binary =  cv2.threshold(gray_frame, 127, 255, cv2.THRESH_BINARY)

    return binary, gray_binary



def Blur(image, mode=None):
    frame = image.copy()

    border_extrapolation_mode = [
        cv2.BORDER_CONSTANT,
        cv2.BORDER_REFLECT,
        cv2.BORDER_REPLICATE,
        cv2.BORDER_WRAP,
        cv2.BORDER_REFLECT101,
        cv2.BORDER_REFLECT_101,
        cv2.BORDER_DEFAULT,
        cv2.BORDER_TRANSPARENT,
        cv2.BORDER_ISOLATED  ## 관심 영역(ROI) 밖은 고려하지 않음
    ]

    # 단순 흐림 효과 함수
    # (입력이미지, 커널크기, 고정점, 테두리 외삽법)
    blur_frame = cv2.blur(frame, (kernel_size, kernel_size), anchor=(-1, -1), borderType=cv2.BORDER_DEFAULT)

    return blur_frame



def Sobel(image):
    frame = image.copy()
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # (입력이미지, 출력이미지 정밀도, X방향 미분차수, Y방향 미분차수, 커널크기, 비율, 오프셋, 테두리 외삽법)
    # 출력이미지 정밀도 : 반환되는 결과 이미지의 정밀도를 설정
    # X, Y방향 미분차수 : 이미지에서 X, Y방향으로 미분할 차수 / X, Y방향 미분차수 합이 1이상이어야 하며, 0은 해당 방향으로 미분하지 않음
    # 커널크기 : 1, 3, 5, 7 등의 홀수 값 Maximum = 31
    # 비율, 오프셋 : 출력 이미지를 반환하기 전에 적용, 주로 시각적으로 확인하기 위해 사용
    sobel_frame = cv2.Sobel(frame, cv2.CV_8U, 1, 0, 3)

    gray_sobel_frame = cv2.Sobel(gray_frame, cv2.CV_8U, 1, 0, 3)

    return sobel_frame, gray_sobel_frame



def Laplacian(image):
    frame = image.copy()

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # (입력이미지, 출력이미지 정밀도, 커널크기, 비율, 오프셋, 테두리 외삽법)
    # 출력이미지 정밀도 : 반환되는 결과 이미지의 정밀도
    # 커널크기 : 라플라시안 필터의 크기, 커널값이 1인 경우 중심값이 -4인 3X3 Aperture Size
    # 비율, 오프셋 : 출력 이미지를 반환하기 전에 적용, 주로 시각적으로 확인하기 위해 사용
    # 픽셀 외삽법 : 이미지 가장자리 부분의 처리 방식을 설정
    laplacian_frame = cv2.Laplacian(frame, cv2.CV_8U, ksize=3)

    gray_laplacian_frame = cv2.Laplacian(gray_frame, cv2.CV_8U, ksize=3)

    return laplacian_frame, gray_laplacian_frame



def Canny(image):
    frame = image.copy()

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # (입력이미지, 하위 임곗값, 상위 임곗값, 소벨 연잔자 마스크 크기, L2 그레디언트)
    # 하위, 상위 임곗값 : 픽셀이 갖는 최솟값과 최댓값을 설정해 검출 / 상위 임곗값보다 큰 기울기를 가지면 해당 픽셀을 가장자리로 간주
    # 소벨 연산자 마스크 크기 : 소벨 연산을 활용하므로 소벨 마스크의 크기를 설정
    # L2 그레디언트 : L2-norm으로 방향성 그레디언트를 정확하게 계산할지, L1-norm으로 속도는 빨라도 정확성을 낮출지 선택
    canny_frame = cv2.Canny(frame, 127, 255)

    gray_canny_frame = cv2.Canny(gray_frame, 127, 255)

    return canny_frame, gray_canny_frame



def HSV(image):
    frame = image.copy()

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 각 단일 채널로 분리
    h, s, v = cv2.split(hsv_frame)

    # Hue 범위를 조정하여 특정 색상의 범위만 출력
    # (입력 이미지, 낮은 범위, 높은 범위) / 낮은 범위 ~ 높은 범위 사이의 요소를 추출
    h = cv2.inRange(h, 11, 30)

    # 추출한 영역을 mask를 사용해 이미지 위에 덧씌워 해당 부분만 출력
    # (입력이미지1, 입력이미지2, 마스크) / 입력이미지1과 입력이미지2의 픽셀 이진값이 동일한 영역만 AND연산하여 변환
    # 마스크 영역이 존재하면 마스크 영역만 AND dustks
    orange = cv2.bitwise_and(hsv_frame, hsv_frame, mask=h)
    orange = cv2.cvtColor(orange, cv2.COLOR_HSV2BGR)


    # 배열 병합 / 빨간색은 0 ~ 5, 17 ~ 179의 범위로 나뉨 / 두 부분을 합쳐서 한번에 출력하기 위해 사용
    lower_red = cv2.inRange(hsv_frame, (0, 80, 80), (5, 255, 255))
    upper_red = cv2.inRange(hsv_frame, (170, 100, 100), (180, 255, 255))

    lower_orange = cv2.inRange(hsv_frame, (11, 100, 80), (30, 255, 255))
    # upper_orange = cv2.inRange(hsv_frame, (170, 100, 100), (180, 255, 255))

    lower_green = cv2.inRange(hsv_frame, (60, 75, 80), (100, 255, 255))
    # upper_blur = cv2.inRange(hsv_frame, (170, 100, 100), (180, 255, 255))
    
    # (입력이미지1, 가중치1, 입력이미지2, 가중치2, 추가합, 정밀도)
    # 정밀도 : 출력이미지의 정밀도를 설정, 할당하지 않을 경우 입력이미지1과 같은 정밀도로 할당
    # 두 이미지를 합치는 것이므로 가중치1과 2의 값은 1.0, 추가합은 사용하지 않으므로 0.0
    # dst = src1 x alpha + src2 x beta + gamma
    added_red = cv2.addWeighted(lower_red, 1.0, upper_red, 1.0, 0.0)

    red = cv2.bitwise_and(hsv_frame, hsv_frame, mask=added_red)
    red = cv2.cvtColor(red, cv2.COLOR_HSV2BGR)

    return hsv_frame, h, s, v, orange, red



def Contour(image):
    frame = image.copy()

    # 이진화된 이미지만 가능
    # 검색 방법
    search_mode = [
        cv2.RETR_EXTERNAL,  # 외곽 윤곽선만 검출, 계층구조를 구성하지 않는다.
        cv2.RETR_LIST,  # 모든 윤곽선을 검출, 계층구조를 구성하지 않는다.
        cv2.RETR_CCOMP,  # 모든 윤곽선을 검출, 계층구조는 2단계로 구성
        cv2.RETR_TREE  # 모든 윤곽선을 검출, 계층구조를 모두 형성 (Tree 구조)
    ]
   
    # 근사화 방법
    approxy_mode = [
        cv2.CHAIN_APPROX_NONE,  # 윤곽점들의 모든 점을 반환
        cv2.CHAIN_APPROX_SIMPLE,  # 윤곽점들을 단순화 / 수평, 수직 및 대각선 요소를 압축하고 끝점만 남김
        cv2.CHAIN_APPROX_TC89_KCOS,  # 프리먼 체인 코드에서의 윤곽선으로 적용
        cv2.CHAIN_APPROX_TC89_L1  # 프리먼 체인 코드에서의 윤곽선으로 적용
    ]

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 이진화
    _, gray_binary =  cv2.threshold(gray_frame, 127, 255, cv2.THRESH_BINARY)


    # 반전
    gray_binary = cv2.bitwise_not(gray_binary)


    """
    이진화 이미지에서 윤곽선을 검색
    윤곽선, 계층구조 = (이진화 이미지, 검색 방법, 근사화 방법)
    윤곽선 : Numpy 구조의 배열로 검출된 윤곽선 지점들
    계층구조 : 윤곽선의 계층구조, 각 윤곽선에 해당하는 속성 정보
    """
    contours, hierarchy = cv2.findContours(gray_binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)


    # 검출된 윤곽선을 그림
    # (이미지, [윤곽선], 윤곽선인덱스, (B, G, R) 두께, 선형 타입)
    cv2.drawContours(frame, contours, -1, (0, 0, 255), 2)
    

    # for i in range(len(contours)):
    #     cv2.putText(image, str(i), tuple(contours[i][0][0]), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 1)
        # print(i, hierarchy[0][i])

    return frame

        

def Channel_Split_Merge(image):
    frame = image.copy()

    b, g, r = cv2.split(frame)

    # 분리된 채널을 병합해 하나의 이미지로 합침
    inverse = cv2.merge((r, g, b))

    # Numpy를 이용한 채널 분리 / 이미지[Height, Width, Channel]
    b = frame[:, :, 0]
    g = frame[:, :, 1]
    r = frame[:, :, 2]

    # 빈 이미지
    height, width, channel = frame.shape
    zero = np.zeros((height, width, 1), dtype=np.uint8)

    # Red 채널 영역이 모두 흑백 이미지로 변경
    bgz = cv2.merge((b, g, zero))

    return b, g, r, bgz



def Morphological_Transformation(image):
    """
    구조 요소(Element) 생성 (Kernel_shape, Kernel_size, Center_point)
    Kernel_shape : Rect, Cross, Ellipse
    Kernel_size : 구조 요소의 크기, 너무 작으면 커널의 형태는 영향을 받지 않는다.
    중심점 or 고정점 : 커널의 중심, 필수 매개변수가 아니며 설정하지 않을 경우 사용되는 함수에서 결정
    중심점을 할당하지 않을 때 조금 더 유동적인 커널이 된다.
    """
    frame = image.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))

    # 생성된 구조를 통해서 모폴로지 변환 적용
    # 고정점(anchor)를 (-1, -1)로 할당할 경우 커널의 중심부에 고정점이 위치

    # 모폴로지 변환 팽창(Diliation) / (원본배열, 구조요소, 고정점, 반복횟수, 테두리 외삽법, 테두리 색상)
    dilate = cv2.dilate(frame, kernel, anchor=(-1, -1), iterations=5)

    # 모폴로지 변환 침식 (Erosion) / (원본배열, 구조요소, 고정점, 반복횟수, 테두리 외삽법, 테두리 색상)
    erosion = cv2.erode(frame, kernel, anchor=(-1, -1), iterations=5)

    # Numpy 연결 함수(np.concatenate)로 (원본이미지, 팽창결과, 침식결과)를 하나의 이미지로 연결 / (연결할 이미지 배열들, 축방향)
    # axis=0 일 경우 세로 방향 / OpenCV의 수평 연결함수(cv2.hconcat), 수직 연결함수(cv2.vconcat)로도 이미지 연결 가능
    set_morph = np.concatenate((frame, dilate, erosion), axis=1)

    return dilate, erosion, set_morph



def Morphological_Calculate(image, contour_image, mode):
    """
    구조 요소(Element) 생성 (Kernel_shape, Kernel_size, Center_point)
    Kernel_shape : Rect, Cross, Ellipse
    Kernel_size : 구조 요소의 크기, 너무 작으면 커널의 형태는 영향을 받지 않는다.
    중심점 or 고정점 : 커널의 중심, 필수 매개변수가 아니며 설정하지 않을 경우 사용되는 함수에서 결정
    중심점을 할당하지 않을 때 조금 더 유동적인 커널이 된다.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))

    # 8가지의 연산방법
    calc_mode = [
        cv2.MORPH_DILATE,
        cv2.MORPH_ERODE,
        cv2.MORPH_OPEN,
        cv2.MORPH_CLOSE,
        cv2.MORPH_GRADIENT,
        cv2.MORPH_TOPHAT,
        cv2.MORPH_BLACKHAT,
         
        # 이놈은 연산법이 다르므로 사용 못함.
        # cv2.MORPH_HITMISS 
    ]

    # 생성된 구조 요소를 활용해 모폴로지 변환 적용
    # (원본배열, 연산방법, 구조요소, 고정점, 반복횟수, 테두리 외삽법, 테두리 색상) / 연산방법에 따라 연산 결과가 달라짐
    # 연산방법에서는 팽창함수와 침식함수도 포함
    morph_calcul_frame = cv2.morphologyEx(contour_image, calc_mode[mode], kernel, iterations=5)

    calcul_mode = []
    for num in range(0, len(calc_mode)):
        calcul_frame = cv2.morphologyEx(contour_image, calc_mode[num], kernel, iterations=5)
        calcul_mode.append(calcul_frame)

    axis_1 = np.concatenate((calcul_mode[0], calcul_mode[1], calcul_mode[2]), axis=1)
    axis_0 = np.concatenate((calcul_mode[3], calcul_mode[4], calcul_mode[5]), axis=1)
    axis_2 = np.concatenate((image, image, calcul_mode[6]), axis=1)
    
    set_morph_calcul = np.concatenate((axis_1, axis_0, axis_2), axis=0)

    return morph_calcul_frame, set_morph_calcul



def Hough_Transform(image):
    frame = image.copy()
    multi_scale_canvas = image.copy()
    progressive_canvas = image.copy()

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    multi_scale_canny_frame = cv2.Canny(gray_frame, 127, 255, apertureSize=5,  L2gradient=True)
    progressive_canny_frame = cv2.Canny(gray_frame, 127, 255, apertureSize=5,  L2gradient=True)


    """
    (검출할 이미지, 거리, 각도, 임곗값, 거리약수, 각도약수, 최소각도, 최대각도)
    거리, 각도 : 누산 평면에서 사용되는 해상도 / 거리 - 단위:픽셀, 0.0 ~ 1.0 / 각도 - 단위:라디안 0 ~ 180
    임곗값 : 허프 변환 알고리즘이 직선을 결정하기 위해 만족해야 하는 누산 평면의 값 / 직선으로 판단할 최소한의 동일 개수 (작은값 : 정확도 감소, 검출 증가 / 큰값 : 정확도 증가, 검출 감소)
    누산평면 : 각도 x 거리 의 차원을 갖는 2차원 히스토그램으로 구성
    거리약수, 각도약수 : 거리와 각도에 대한 약수(Divisor) / 둘다 값이 0이라면 표준허프변환, 둘중 하나라도 0이 아니면 멀티 스케일 허프 변환
    최소각도, 최대각도 : 검출할 각도의 범위
    """
    # 검출을 통해 반환된 변수는 (N, 1, 2)차원 / 거리(rho)와 각도(theta)가 저장 되있음
    multi_scale_lines = cv2.HoughLines(multi_scale_canny_frame, 0.8, np.pi/180, 100, srn = 100, stn = 200,
                           min_theta = 2, max_theta = np.pi)
    
    """
    (검출할 이미지, 거리, 각도, 임곗값, 최소선 길이, 최대선 간격)
    최소선 길이 : 검출된 직선이 가져야하는 최소한 선의 길이 설정값보다 낮은 경우 직선으로 간주하지 않는다. 
    최대선 간격 : 검출된 직선들 사이의 최대 허용 간격, 설정값보다 낮은 경우 직선으로 간주하지 않는다.
    """
    # 검출을 통해 반환된 변수는 (N, 1, 4)차원 / 마지막 차원에서 (x1, y1, x2, y2)의 순서로 시작점과 끝점 표시
    progressive_lines = cv2.HoughLinesP(progressive_canny_frame,  1, np.pi/180, 130, 
                                       minLineLength = 20, maxLineGap = 1)
    

    for i in multi_scale_lines:
        rho, theta = i[0]
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        scale = frame.shape[0] + frame.shape[1]

        x1 = int(x0 + scale * (-b))
        y1 = int(y0 + scale * a)
        x2 = int(x0 - scale * (-b))
        y2 = int(y0 - scale * a)

        cv2.line(multi_scale_canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.circle(multi_scale_canvas, (int(x0), int(y0)), 3, (255, 0, 0), 5, cv2.FILLED)

    
    for i in progressive_lines:
        cv2.line(progressive_canvas, (int(i[0][0]), int(i[0][1])), (int(i[0][2]), int(i[0][3])), (0, 0, 255), 2)

    return multi_scale_canvas, progressive_canvas


if category == "image":
    image = cv2.imread(video_path)

    hsv_frame, h, s, v, orange, red = HSV(image)

    edge_red = cv2.Laplacian(red, -2)

    params = cv2.SimpleBlobDetector_Params()

    # 원하는 설정값으로 파라미터 조정
    params.minThreshold = 10
    params.maxThreshold = 200
    params.filterByArea = True
    params.minArea = 1500

    # SimpleBlobDetector 객체 생성
    detector = cv2.SimpleBlobDetector_create(params)
    
    points = detector.detect(edge_red)

    image_draw = cv2.drawKeypoints(image, points, np.array([]), (0,0,255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    gray_frame = GrayScale(image)

    gauss_frame = cv2.GaussianBlur(gray_frame, (3, 3), 0)

    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    _, otsu = cv2.threshold(gray_frame, 0, 255, cv2.THRESH_OTSU)
    _, otsu_frame1 = cv2.threshold(gray_frame, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, otsu_frame2 = cv2.threshold(gray_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_frame3 = cv2.threshold(gauss_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapive_frame = cv2.adaptiveThreshold(gray_frame, threshold, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 467, 37)
    gauss_adapive_frame = cv2.adaptiveThreshold(gauss_frame, threshold, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 467, 37)
    
    contour_frame = Contour(image)
    morph_calcul_frame, set_morph_calcul = Morphological_Calculate(image, contour_frame, 3)


    contours, _ = cv2.findContours(otsu_frame3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)  # 영역 경계 좌표(x, y, 너비, 높이)

        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # 사각형 그리기
        cv2.putText(image, "Red", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)




    # cv2.imshow("picture", image_draw)
    # cv2.imshow("edge_image", edge_red)
    # cv2.imshow("red", red)


    # cv2.imshow("Binary Image", adapive_frame)
    # cv2.imshow("Otsu Image", gauss_adapive_frame)
    # cv2.imshow("Otsu with Binary Flag", otsu_frame1)
    # cv2.imshow("Otsu with Additive Flag", otsu_frame2)
    # cv2.imshow("Gauss", gauss_frame)
    cv2.imshow("Gauss2", image)

    cv2.waitKey()

else:

    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            print("웹캠을 열수 없습니다.")
            break

        frame = cv2.resize(frame, (width, height))

    #---------------------------------------------------------------------------------------------------------

        gray_frame = GrayScale(frame)

    #---------------------------------------------------------------------------------------------------------

        binary_frame, gray_binary_frame = Binary(frame)

    #---------------------------------------------------------------------------------------------------------

        blur_frame = Blur(frame)

    #---------------------------------------------------------------------------------------------------------

        sobel_frame, gray_sobel_frame = Sobel(frame)

    #---------------------------------------------------------------------------------------------------------

        laplacian_frame, gray_laplacian_frame = Laplacian(frame)

    #---------------------------------------------------------------------------------------------------------

        canny_frame, gray_canny_frame = Canny(frame)

    #---------------------------------------------------------------------------------------------------------

        hsv_frame, h, s, v, orange, red = HSV(frame)

    #---------------------------------------------------------------------------------------------------------

        b, g, r, bgz = Channel_Split_Merge(frame)
        b_g_r = np.concatenate((b, g, r), axis=1)

    #---------------------------------------------------------------------------------------------------------

        contour_frame = Contour(frame)

    #---------------------------------------------------------------------------------------------------------

        dilation, erosion, set_morph = Morphological_Transformation(frame)

    #---------------------------------------------------------------------------------------------------------

        morph_calcul_frame, set_morph_calcul = Morphological_Calculate(frame, contour_frame, 6)

    #---------------------------------------------------------------------------------------------------------
        # 이놈 주석처리 안해두면 렉걸림    
        multi_scale_hough_frame, progressive_hough_frame = Hough_Transform(frame)

    #---------------------------------------------------------------------------------------------------------



    #---------------------------------------------------------------------------------------------------------
    
        # gauss_frame = cv2.GaussianBlur(mask_in_frame, (3, 3), 0)
        # canny_to_gauss = cv2.Canny(gauss_frame, 150, 200)


        # # 이진화
        # frame = cv2.adaptiveThreshold(gray_frame, threshold, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 467, 37)
        # cv2.putText(frame, f"Threshold : {threshold}", (20, 20), cv2.FONT_HERSHEY_COMPLEX, 1, (20, 120, 200), 2)

        # 코너 검출
        # corners = cv2.goodFeaturesToTrack(gray_frame, 100, 0.01, 5, blockSize=3, useHarrisDetector=True, k=0.03)
        
        # for i in corners:
        #     x, y = i[0]
        #     cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), 2)


        cv2.imshow("morph_calcul_frame", morph_calcul_frame)

        key = cv2.waitKey(1)

        if key == ord("q"):
            break

    cap.release()
cv2.destroyAllWindows()
