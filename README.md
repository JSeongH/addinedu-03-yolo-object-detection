# deeplearning-repo-2
  - 자율 주행 차량을 위한 객체 인식을 구현하고 동영상을 통해 시연한다.
## 시연

# 개발자 소개

### **강소희** Data Labeling 및 Yolo 버전별 비교 및 Training
### **문서영** Data Labeling 및 자료 수집
### **박성준** Line Detection
### **윤승구** 
### **조성호** 팀장, GUI 제작 및 Data Labeling


### 프레젠테이션 제작 중
https://docs.google.com/presentation/d/1NLL-hCcgQd6KIzOE16hZ8M1Slx2JfaAaS_rDXG6gFvU/edit#slide=id.g2a6a870480e_1_158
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

[Screencast from 12-01-2023 07:47:29 PM.webm](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/dd6c9306-13ba-4ba6-be78-cb393c228ad5) 

<br>

**보완점**
  1. 도로 라인을 정확히 그리지 못한다.
  2. FPS 저하가 일어나므로 코드 최적화 필요
  3. 점선의 경우 화면 아랫쪽과 인접하지 않으면 아예 인식이 안됨.


# GUI
![Screenshot from 2023-11-28 17-55-10](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/6fd6de08-d7f0-4595-a42f-c661fd36e5dd)

  - ## 구현 목표 <br>
    
    - [X] Load : 사진 혹은 동영상을 불러온다. 동영상의 경우 "Video Play" 기능이 나타난다.
    - [X] Save : 사진, 동영상 혹은 WebCam을 이미지로 저장한다. 특정 경로를 설정할 경우 해당 경로로만 이미지가 저장된다.<br>
    		  - 보완할 점 : 저장할 파일 이름을 직접 지정하고 저장하는 기능 구현 필요? / display 공간에 text 출력시 이전 이미지가 사라진다.
    - [X] Cam : WebCam을 불러온다. On, Off가 가능하다.<br>
                - 보완할 점 : Cam을 켯다가 끌경우 마지막 Cam 장면을 남길 것인가 아니면 Display를 초기화면으로 할 것인가?
    - [X] Clear : GUI 내의 display 공간에 있는 사진, 동영상 혹은 WebCam을 지운다.<br>
    		  - 보완할 점 : 동영상이 재생중에는 Clear가 안됨. / 이전에 띄운 사진은 동영상 뒤에 남아있다.

    - Video Play
        - [ ] Play : 동영상 재생 혹은 정지
        - [ ] << , >> : 영상 10초 전후로 이동
        - [ ] 동영상 시간 표시
        - [ ] 동영상 재생 구간 설정 기능
        - [ ] 동영상 배속 기능

    - Setting
   
        1. Object Detection Option
           - [ ] Use : Object Detection 기능을 사용 유무<br>
                       사용시 All / Person / Road / Ather 중 선택에서 감지 표시 가능 
           - [X] Text : 차량 주행 중 특정 상황에 대한 문구를 동영상 안팎 중 어디로 할지 정하는 기능 In, Out<br>
                        In - 동영상 좌측 상단에 문구 표시 (ex STOP)<br>
                        Out - 동영상 상단에 문구 표시 <br>
                        - 보완할 점 : display에 문자를 표기할 때 좌측 상단으로 옮길 것.
      
        3. Video Processing
           - [X] HSV : GUI에 표시되는 이미지의 명도를 조절
           - [X] Blur : GUI에 표시되는 이미지의 흐릿함 조절<br>
           		- 보완할 점 : Blur 후 저장을 해도 원본 이미지로 저장이 된다. 동영상은 영향을 받지 않았다. 
           		
           		
    - To Do
        
        1. Text 출력후 일정 시간이 지나면 출력문자는 사라질 것.
        2. 위 보안할 점들을 보완할 것
        3. WebCam과 연결해 볼것.
        4. 저장할 시 저장하기 전 세팅 옵션값도 같이 저장되도록 할 것
        5. Load로 다른 것을 불러올 경우 이전 이미지는 없어 질 것. 	




