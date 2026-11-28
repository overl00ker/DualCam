#ifndef PHYSICS_METRICS_H
#define PHYSICS_METRICS_H

#include <opencv2/core.hpp>

struct ResidualFit {
    bool valid = false;
    long long pixels = 0;
    double offset = 0.0;
    double dk = 0.0;
    double drx = 0.0;
    double dry = 0.0;
    double dSigma2 = 0.0;
    double rmsTotal = 0.0;
    double rmsOffset = 0.0;
    double rmsRadiometric = 0.0;
    double rmsGeometric = 0.0;
    double rmsDefocus = 0.0;
    double rmsResidual = 0.0;
    double mean1 = 0.0;
    double mean2 = 0.0;
    double meanSq1 = 0.0;
    double meanSq2 = 0.0;
    double rmsGradient = 0.0;
    double rmsLaplacian = 0.0;
};

ResidualFit fitResidual(const cv::Mat& cam1, const cv::Mat& cam2, const cv::Mat& valid, double k, int clip);

#endif
