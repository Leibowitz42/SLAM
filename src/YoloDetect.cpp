#include <iostream>
#include "yolov8_seg_onnx.h"
#ifdef USE_TENSORRT
#include "yolov8_seg_trt.h"
#endif
#include <opencv2/core.hpp> // For cv::Scalar
#include<time.h>
#include<opencv2/opencv.hpp>
#include <YoloDetect.h>
#include <set>
#include <cstdlib>
#include <cstring>

// using namespace dnn;
// using namespace dnn;
static bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

YoloDetection::YoloDetection()
{
    std::cout << "Loading Yolo model..." << std::endl;

#ifdef USE_TENSORRT
    // When compiled on Jetson/TensorRT, default to the Hardware engine backend. 
    std::string model_path_seg = "models/yolo26n-seg.engine";
#else
    // When compiled on PC, default to the ONNX graph backend.
    std::string model_path_seg = "models/yolo26n-seg.onnx";
#endif
    if (const char* env_model = std::getenv("SLAM_MODEL_PATH")) {
        if (env_model[0] != '\0') {
            model_path_seg = env_model;
        }
    }
    std::cout << "[Config] YOLO model path: " << model_path_seg << std::endl;

#ifdef USE_TENSORRT
    if (endsWith(model_path_seg, ".engine")) {
        mpModel = new Yolov8SegTrt();
    } else if (endsWith(model_path_seg, ".onnx")) {
        mpModel = new Yolov8SegOnnx();
    } else {
        std::cerr << "Unsupported model extension for: " << model_path_seg << std::endl;
        mpModel = nullptr;
        return; // Exit constructor if model type is unsupported
    }
#else
    if (endsWith(model_path_seg, ".onnx")) {
        mpModel = new Yolov8SegOnnx();
    } else {
        std::cerr << "Only ONNX formats are supported on this PC setup: " << model_path_seg << std::endl;
        mpModel = nullptr;
        return; // Exit constructor if model type is unsupported
    }
#endif

    // loading model
    if (mpModel && mpModel->ReadModel(model_path_seg, true)) {
		std:: cout << "read net ok!" << std::endl;
	}
    else {
        std:: cout << "read net failed!" << endl;
		// return -1;
	}

    mvDynamicNames = {"person"};
    mvCandidateNames = {"chair", "book"};

    if (const char* env_viewer = std::getenv("SLAM_USE_VIEWER")) {
        mbDrawVis = (std::atoi(env_viewer) != 0);
    }

    if (mpModel) {
        mvAllowedClassMask.assign(mpModel->_className.size(), 0);
        for (size_t i = 0; i < mpModel->_className.size(); ++i) {
            const std::string& cname = mpModel->_className[i];
            if (std::find(mvDynamicNames.begin(), mvDynamicNames.end(), cname) != mvDynamicNames.end()) {
                mvAllowedClassMask[i] = 2; // absolute dynamic
            } else if (std::find(mvCandidateNames.begin(), mvCandidateNames.end(), cname) != mvCandidateNames.end()) {
                mvAllowedClassMask[i] = 1; // candidate semi-dynamic
            }
        }
    }

    // 初始化实例跟踪器
    mNextGlobalID = 1;  // 全局ID从1开始

}

YoloDetection::~YoloDetection()
{
    mvDynamicNames.clear();
    mvCandidateNames.clear();
    mvDynamicArea.clear();
    mvPersonArea.clear();
    mvDynamicMask.clear();
    mvCandidateMask.clear();
    mmDetectMap.clear();
    
    mTrackedInstances.clear();
    mAvailableIDs.clear();
    
    mask.release();
    objectMask.release();
    mInstanceMap.release();
    
    if(mpModel) {
        delete mpModel;
        mpModel = nullptr;
    }
}

bool YoloDetection::Detect()
{
    mbGpuEroded = false;
    if (mRGB.empty() || !mpModel) {
        std::cout << "Read image failed!" << std::endl;
        return false;
    }

    cv::Mat img = mRGB;
    cv::Mat image = mRGB;

    static bool sGpuPostproc = []() {
        if (const char* env_gp = std::getenv("SLAM_GPU_POSTPROC")) {
            return std::atoi(env_gp) != 0;
        }
        return true;
    }();
    static bool sGpuPostprocLogged = false;
    if (!sGpuPostprocLogged) {
        std::cout << "[Config] GPU Postproc: "
                  << (sGpuPostproc ? "ENABLED" : "DISABLED")
                  << " (backend_supported=" << (mpModel->SupportsGpuPostproc() ? 1 : 0)
                  << ", draw_vis=" << (mbDrawVis ? 1 : 0) << ")" << std::endl;
        sGpuPostprocLogged = true;
    }

    // Fast path: end-to-end GPU semantic post-processing (skip 3.28MB output1 D2H, CPU mask resize/exp, CPU erode)
    if (sGpuPostproc && !mbDrawVis && mpModel->SupportsGpuPostproc()) {
        std::vector<RawSegDetection> rawDets;
        mmDetectMap.clear();
        mvDynamicArea.clear();

        if (!mpModel->DetectRawBoxesGpu(image, mvAllowedClassMask, rawDets) || rawDets.empty()) {
            UpdateInstanceTracker({}, {});
            mInstanceMap.create(image.size(), CV_8UC1);
            mInstanceMap.setTo(0);
            mbGpuEroded = true;
            mvDynamicArea.push_back(cv::Rect2i(1, 1, 1, 1));
            return true;
        }

        std::vector<cv::Rect2f> candidateBboxes;
        std::vector<std::string> candidateClassNames;
        std::vector<int> candidateIndices;
        candidateBboxes.reserve(rawDets.size());
        candidateClassNames.reserve(rawDets.size());
        candidateIndices.reserve(rawDets.size());

        for (int i = 0; i < (int)rawDets.size(); ++i) {
            const int cid = rawDets[i].classId;
            if (cid < 0 || cid >= (int)mvAllowedClassMask.size()) continue;
            if (mvAllowedClassMask[cid] == 1) {
                candidateBboxes.push_back(rawDets[i].box);
                candidateClassNames.push_back(mpModel->_className[cid]);
                candidateIndices.push_back(i);
            }
        }

        std::vector<int> globalIDs = UpdateInstanceTracker(candidateBboxes, candidateClassNames);
        std::vector<int> detToCandIdx(rawDets.size(), -1);
        for (size_t c = 0; c < candidateIndices.size(); ++c) {
            detToCandIdx[candidateIndices[c]] = (int)c;
        }

        std::vector<GpuMaskInstance> gpuInsts;
        gpuInsts.reserve(rawDets.size());
        for (int i = 0; i < (int)rawDets.size(); ++i) {
            const RawSegDetection& d = rawDets[i];
            if (d.classId < 0 || d.classId >= (int)mvAllowedClassMask.size()) continue;
            const uint8_t clsType = mvAllowedClassMask[d.classId];
            int label = 0;
            if (clsType == 2) {
                label = 255;
            } else if (clsType == 1) {
                int cidx = detToCandIdx[i];
                if (cidx >= 0 && cidx < (int)globalIDs.size()) {
                    int sid = globalIDs[cidx];
                    if (sid > 0 && sid < 250) label = sid;
                }
            }
            if (label == 0) continue;

            GpuMaskInstance inst;
            inst.x1 = d.box.x;
            inst.y1 = d.box.y;
            inst.x2 = d.box.x + d.box.width;
            inst.y2 = d.box.y + d.box.height;
            inst.label = label;
            std::memcpy(inst.coeffs, d.coeffs, sizeof(inst.coeffs));
            gpuInsts.push_back(inst);

            mmDetectMap[mpModel->_className[d.classId]].push_back(
                cv::Rect2i(d.box.x, d.box.y, d.box.width, d.box.height));
        }

        if (mvDynamicArea.empty()) {
            mvDynamicArea.push_back(cv::Rect2i(1, 1, 1, 1));
        }

        if (mpModel->BuildInstanceMapGpu(image.cols, image.rows, gpuInsts, true, mInstanceMap)) {
            mbGpuEroded = true;
            return true;
        }
        mInstanceMap.create(image.size(), CV_8UC1);
        mInstanceMap.setTo(0);
        mbGpuEroded = true;
        return false;
    }

    // Legacy / PC ONNX / Visualization path
    static std::vector<cv::Scalar> sColors;
    if (mbDrawVis && sColors.empty()) {
        sColors.reserve(80);
        srand(0);
        for (int i = 0; i < 80; i++) {
            sColors.emplace_back(rand() % 256, rand() % 256, rand() % 256);
        }
    }

    std::vector<OutputParams> result;
    mInstanceMap.create(image.size(), CV_8UC1);
    mInstanceMap.setTo(0);
#ifdef USE_TENSORRT
    if (mpModel->OnnxDetectGpu(image, result)) {
#else
    if (mpModel->OnnxDetect(image, result)) {
#endif
        std::vector<cv::Rect2f> candidateBboxes;
        std::vector<std::string> candidateClassNames;
        std::vector<int> candidateIndices;

        for (int i = 0; i < (int)result.size(); i++) {
            const int cid = result[i].id;
            if (cid < 0 || cid >= (int)mvAllowedClassMask.size()) continue;
            if (mvAllowedClassMask[cid] == 1) {
                candidateBboxes.push_back(result[i].box);
                candidateClassNames.push_back(mpModel->_className[cid]);
                candidateIndices.push_back(i);
            }
        }

        std::vector<int> globalIDs = UpdateInstanceTracker(candidateBboxes, candidateClassNames);
        std::vector<int> detToCandIdx(result.size(), -1);
        for (size_t c = 0; c < candidateIndices.size(); ++c) {
            detToCandIdx[candidateIndices[c]] = (int)c;
        }

        if (mbDrawVis) {
            mask.create(image.size(), CV_8UC3);
            mask.setTo(0);
        }

        for (int i = 0; i < (int)result.size(); i++) {
            const int cid = result[i].id;
            if (cid < 0 || cid >= (int)mvAllowedClassMask.size()) continue;
            const uint8_t clsType = mvAllowedClassMask[cid];
            if (clsType == 0) continue;

            int left = result[i].box.x;
            int top = result[i].box.y;
            if (mbDrawVis) {
                if (result[i].box.area() > 0) {
                    rectangle(img, result[i].box, sColors[cid % 80], 2, 8);
                }
                if (result[i].rotatedBox.size.width * result[i].rotatedBox.size.height > 0) {
                    DrawRotatedBox(img, result[i].rotatedBox, sColors[cid % 80], 2);
                    left = result[i].rotatedBox.center.x;
                    top = result[i].rotatedBox.center.y;
                }
                if (result[i].boxMask.rows && result[i].boxMask.cols > 0) {
                    mask(result[i].box).setTo(sColors[cid % 80], result[i].boxMask);
                }
            }

            if (result[i].box.width <= 0 || result[i].box.height <= 0 || result[i].boxMask.empty())
                continue;

            if (clsType == 2) {
                mInstanceMap(result[i].box).setTo(cv::Scalar(255), result[i].boxMask);
            } else if (clsType == 1) {
                int idx = detToCandIdx[i];
                if (idx >= 0 && idx < (int)globalIDs.size()) {
                    int stableID = globalIDs[idx];
                    if (stableID > 0 && stableID < 250) {
                        mInstanceMap(result[i].box).setTo(cv::Scalar(stableID), result[i].boxMask);
                    }
                }
            }

            if (mbDrawVis) {
                cv::Rect2i DetectArea(left, top, result[i].box.width, result[i].box.height);
                mmDetectMap[mpModel->_className[cid]].push_back(DetectArea);
            }
        }
        if (mvDynamicArea.empty()) {
            mvDynamicArea.push_back(cv::Rect2i(1, 1, 1, 1));
        }
    } else {
        cout << "Detect Failed!" << endl;
    }

    return true;
}


void YoloDetection::GetImage(cv::Mat &RGB)
{
    mRGB = RGB;
}

void YoloDetection::ClearImage()
{
    mRGB = 0;
}

void YoloDetection::ClearArea()
{
    mvPersonArea.clear();
}

// ========== 实例跟踪器实现 ==========

// 分配新ID（优先使用回收的ID）
int YoloDetection::AllocateInstanceID() {
    // 1. 优先使用回收的ID
    if (!mAvailableIDs.empty()) {
        int id = *mAvailableIDs.begin();
        mAvailableIDs.erase(mAvailableIDs.begin());
        return id;
    }
    
    // 2. 如果没有回收的ID，使用新ID
    if (mNextGlobalID < MAX_INSTANCE_ID) {
        return mNextGlobalID++;
    }
    
    // 3. 如果ID用完了，从1开始循环使用
    // 这种情况很少发生，因为会有ID回收
    std::cout << "[Instance Tracker] WARNING: ID pool exhausted, recycling from 1" << std::endl;
    mNextGlobalID = 1;
    return mNextGlobalID++;
}

// 回收ID（当实例被删除时）
void YoloDetection::RecycleInstanceID(int id) {
    if (id > 0 && id < MAX_INSTANCE_ID) {
        mAvailableIDs.insert(id);
        // std::cout << "[Instance Tracker] Recycled ID: " << id << std::endl;
    }
}

float YoloDetection::ComputeIoU(const cv::Rect2f& box1, const cv::Rect2f& box2) {
    // 计算交集区域
    float x1 = std::max(box1.x, box2.x);
    float y1 = std::max(box1.y, box2.y);
    float x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    float y2 = std::min(box1.y + box1.height, box2.y + box2.height);
    
    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    
    // 计算并集区域
    float area1 = box1.width * box1.height;
    float area2 = box2.width * box2.height;
    float union_area = area1 + area2 - intersection;
    
    // 返回IoU
    return intersection / (union_area + 1e-6f);
}

std::vector<int> YoloDetection::UpdateInstanceTracker(
    const std::vector<cv::Rect2f>& bboxes, 
    const std::vector<std::string>& classNames) {
    
    const float IOU_THRESHOLD = 0.3f;  // IoU阈值：大于此值认为是同一物体
    const int MAX_FRAMES_LOST = 30;    // 最大丢失帧数：超过此值删除实例
    
    std::vector<int> detectionToGlobalID(bboxes.size(), -1);
    std::vector<bool> trackedMatched(mTrackedInstances.size(), false);
    std::vector<TrackedInstance> newInstances;  // 收集新实例
    
    // 1. 对每个新检测，找到最佳匹配的已跟踪实例
    for (size_t i = 0; i < bboxes.size(); i++) {
        const cv::Rect2f& newBox = bboxes[i];
        const std::string& className = classNames[i];
        
        float bestIoU = IOU_THRESHOLD;
        int bestMatchIdx = -1;
        
        // 在已跟踪实例中寻找最佳匹配
        for (size_t j = 0; j < mTrackedInstances.size(); j++) {
            if (trackedMatched[j]) continue;  // 已被匹配
            if (mTrackedInstances[j].className != className) continue;  // 类别不同
            
            float iou = ComputeIoU(newBox, mTrackedInstances[j].bbox);
            if (iou > bestIoU) {
                bestIoU = iou;
                bestMatchIdx = j;
            }
        }
        
        if (bestMatchIdx >= 0) {
            // 找到匹配：更新已有实例
            trackedMatched[bestMatchIdx] = true;
            mTrackedInstances[bestMatchIdx].bbox = newBox;
            mTrackedInstances[bestMatchIdx].framesSinceLastSeen = 0;
            detectionToGlobalID[i] = mTrackedInstances[bestMatchIdx].globalID;
        } else {
            // 未找到匹配：先收集新实例，不立即添加
            TrackedInstance newInstance;
            newInstance.globalID = AllocateInstanceID();  // 使用ID分配函数
            newInstance.bbox = newBox;
            newInstance.className = className;
            newInstance.framesSinceLastSeen = 0;
            
            newInstances.push_back(newInstance);
            detectionToGlobalID[i] = newInstance.globalID;
            
            std::cout << "[Instance Tracker] New instance: ID=" << newInstance.globalID 
                      << ", class=" << className << std::endl;
        }
    }
    
    // 循环结束后，统一添加新实例
    for (const auto& newInst : newInstances) {
        mTrackedInstances.push_back(newInst);
    }
    
    // 2. 更新未匹配的实例，并移除长时间未见到的实例
    auto it = mTrackedInstances.begin();
    size_t idx = 0;
    
    while (it != mTrackedInstances.end()) {
        if (idx < trackedMatched.size() && !trackedMatched[idx]) {
            it->framesSinceLastSeen++;
            
            if (it->framesSinceLastSeen > MAX_FRAMES_LOST) {
                std::cout << "[Instance Tracker] Lost: ID=" << it->globalID 
                          << ", class=" << it->className << std::endl;
                
                // 回收ID
                RecycleInstanceID(it->globalID);
                
                it = mTrackedInstances.erase(it);
                // 注意：erase后不增加idx，因为后面的元素会前移
                continue;
            }
        }
        ++it;
        ++idx;
    }
    
    return detectionToGlobalID;
}
