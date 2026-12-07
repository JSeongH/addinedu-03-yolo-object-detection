> **📦 보관본 안내**
> 애드인에듀 ROS·AI 자율주행 과정 3기의 **딥러닝 팀 프로젝트**를 개인 계정에 옮겨 둔 보관본입니다.
>
> | 항목 | 내용 |
> |---|---|
> | 원본 | `addinedu-ros-3rd/deeplearning-repo-2` (커밋 기록·브랜치 그대로) |
> | 기간 · 인원 | 2023.11.17 ~ 2023.12.14 · 5명 (**팀장**) |
> | 내 역할 | 데이터 라벨링, YOLOv8 학습(32 클래스·2,800장), 카메라 캘리브레이션·homography 거리 추정, PyQt5 GUI와 전체 통합 |
> | 기술 | Python, YOLOv8, OpenCV, PyQt5, PyTorch(CUDA 11.8) |
>
> **브랜치**
> - `main` : 최종본 (실행 진입점 `main.py`, 학습된 가중치 `best.pt`, 시연 영상 `test_data/`)
> - `opencv_speed_measurement` : optical flow 속도 측정 시도
> - `teammate-repo/main` : 팀원 저장소 `Object-Detection-for-real-driving` 보관 (이미지 크롤링, MobileNet-SSD 실험)

---

# Object Detection for Autonomous Driving
  - 자율 주행 차량을 위한 객체 인식을 구현하고 동영상을 통해 시연한다.
 <br>
 
# 시연

 <br>
 
# 개발자 소개
 - **강소희** Data labeling 및 YOLO 버전별 비교 및 training
 - **문서영** 인식할 객체 class 정의, YOLO 자료 수집, data labeling 및 자동화 위한 YOLO 모델 학습
 - **박성준** Line detection
 - **윤승구** 
 - **조성호** 팀장, GUI 제작 및 Data labeling, YOLO 모델 학습
 <br>
 
### 프레젠테이션
[Object Detection for Autonomous Driving](https://docs.google.com/presentation/d/1NLL-hCcgQd6KIzOE16hZ8M1Slx2JfaAaS_rDXG6gFvU/edit?usp=sharing)

## 환경 설정
**중요** Opencv와 PyQt5, torch가 충돌이 잘 일어나는 거 같습니다. 반드시 가상환경에서만 설정해 주세요. <br>
<br>
   1. PyTorch설치 (CUDA 11.8) : `pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118` <br>
   2. `pip install -r requriements.txt` <br>
   3. `pip install opencv-python-headless` <br>
<br>

**반드시 위의 순서대로 해주시기 바랍니다. 안그러면 다음과 같이 에러가 날 수 있습니다.** <br>

![Screenshot from 2023-12-13 12-00-36](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/8365fc9d-d331-40de-9107-8bb5ad20af6b)

 - 저희 프로그램은 CUDA 11.8버전을 사용합니다. requirements.txt를 먼저 실행할 경우 torch가 12.1버전으로 설치가 되어 버전 오류로 충돌이 납니다. 그럴 경우 기존 torch를 삭제하고 `pip uninstall torch torchvision` torch 11.8 버전으로 다시 깔아주면 됩니다. <br>


![Screenshot from 2023-12-13 10-14-14](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/1ca08b4b-321d-4cc5-b569-ab95818d93f6)

 - Opencv와 PyQt5간 오류로 `pip install opencv-python-headless`를 설치하여 해결할 수 있습니다. 만약 headless를 먼저 설치하셨다면 다시 삭제하시고 재설치 해주시기 바랍니다.


![Screenshot from 2023-12-13 14-03-30](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/89c49469-2656-4220-bc52-b5510187295b)

 - 위 오류가 발생하면 opencv dependency 문제가 발생하면 `pip uninstall opencv-python-headless` 하고 터미널을 재부팅한 후 실행시키면 문제없이 돌아갑니다. (headless 설치하고 삭제해도 2번의 문제가 재발하지 않았습니다.)



# 시스템 구성도

# 협업툴


# Line Detection



