#include "kernels.hpp"
#include <opencv2/opencv.hpp>

// Helpers: wrap raw buffers as cv::Mat without copying
static inline cv::Mat mat_u8(int H,int W,unsigned char* p){ return cv::Mat(H,W,CV_8U,p); }
static inline cv::Mat mat_u8_ro(int H,int W,const unsigned char* p){ return cv::Mat(H,W,CV_8U,const_cast<unsigned char*>(p)); }

void launch_grayscale_u8(const unsigned char* d_rgb, unsigned char* d_gray, int W, int H, cudaStream_t){
  // d_rgb is HxWx3 RGB (uint8)
  cv::Mat rgb(H, W, CV_8UC3, const_cast<unsigned char*>(d_rgb));
  cv::Mat bgr; cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  cv::Mat gray = mat_u8(H,W,d_gray);
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
}

void launch_conv2d_f32(const float* d_in, float* d_out, int W, int H, const float* d_k, int ksz, cudaStream_t){
  cv::Mat in(H,W,CV_32F,const_cast<float*>(d_in));
  cv::Mat out(H,W,CV_32F,d_out);
  cv::Mat kernel(ksz,ksz,CV_32F,const_cast<float*>(d_k));
  cv::filter2D(in, out, -1, kernel, cv::Point(-1,-1), 0, cv::BORDER_REPLICATE);
}

void launch_sobel_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H, cudaStream_t){
  cv::Mat in  = mat_u8_ro(H,W,d_in);
  cv::Mat gx, gy, mag, out;
  cv::Sobel(in, gx, CV_32F, 1,0,3);
  cv::Sobel(in, gy, CV_32F, 0,1,3);
  cv::magnitude(gx, gy, mag);
  mag.convertTo(out, CV_8U);
  out.copyTo(mat_u8(H,W,d_out));
}

void launch_unsharp_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H, float alpha, cudaStream_t){
  cv::Mat in  = mat_u8_ro(H,W,d_in);
  cv::Mat inf, blurf, sharpf, out;
  in.convertTo(inf, CV_32F);
  cv::blur(inf, blurf, {3,3});
  sharpf = inf + alpha*(inf - blurf);
  sharpf.convertTo(out, CV_8U);
  out.copyTo(mat_u8(H,W,d_out));
}

void launch_adaptive_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H,
                        float sigma_sp, float sigma_int, cudaStream_t){
  cv::Mat in  = mat_u8_ro(H,W,d_in);
  cv::Mat out = mat_u8(H,W,d_out);
  // OpenCV bilateral: diameter 5 approx our CUDA version
  cv::bilateralFilter(in, out, /*d*/5, /*sigmaColor*/sigma_int, /*sigmaSpace*/sigma_sp);
}
