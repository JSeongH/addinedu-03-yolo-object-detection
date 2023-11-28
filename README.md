# deeplearning-repo-2

# 시스템 구상도

# 협업툴

# 

# GUI
![Screenshot from 2023-11-27 19-05-38](https://github.com/addinedu-ros-3rd/deeplearning-repo-2/assets/91608731/5fcaa6d6-2f8d-44fc-9d70-bcf8dfda7ec9)

  - ## 구현 목표 <br>
    
    - [X] Load : 사진 혹은 동영상을 불러온다. 동영상의 경우 "Video Play" 기능이 나타난다.
    - [X] Save : 사진, 동영상 혹은 WebCam을 이미지로 저장한다. 특정 경로를 설정할 경우 해당 경로로만 이미지가 저장된다.
    		  - 보완할 점 : 저장할 파일 이름을 직접 지정하고 저장하는 기능 구현 필요?
    - [ ] Cam : WebCam을 불러온다. On, Off가 가능하다.
    - [X] Clear : GUI 내의 display 공간에 있는 사진, 동영상 혹은 WebCam을 지운다.
    		  - 보완할 점 : 동영상이 재생중에는 Clear가 안됨.

    - Video Play
        - [ ] Play : 동영상 재생 혹은 정지
        - [ ] << , >> : 영상 10초 전후로 이동
        - [ ] 동영상 시간 표시
        - [ ] 동영상 재생 구간 설정 기능
        - [ ] 동영상 배속 기능

    - Setting
   
        1. Object Detection Option
           - [ ] Use : Object Detection 기능을 사용 유무
                       사용시 All / Person / Road / Ather 중 선택에서 감지 표시 가능 
           - [X] Text : 차량 주행 중 특정 상황에 대한 문구를 동영상 안팎 중 어디로 할지 정하는 기능 In, Out
                        In - 동영상 좌측 상단에 문구 표시 (ex STOP)
                        Out - 동영상 상단에 문구 표시 
                        - 보완할 점 : display에 문자를 표기할 때 좌측 상단으로 옮길 것.
      
        3. Video Processing
           - [ ] HSV : GUI에 표시되는 이미지의 명도를 조절
           - [ ] Blur : GUI에 표시되는 이미지의 흐릿함 조절
