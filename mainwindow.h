#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QtCharts/QChartView>
#include <QtCharts/QLineSeries>
#include <QtCharts/QValueAxis>
#include <QtCharts/QChart>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/background_segm.hpp>

#include "exif_writer.h"
#include "resource_monitor.h"
#include "physics_metrics.h"

#include <deque>
#include <vector>
#include <array>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <QString>
#include <QKeySequence>
#include <QShortcut>
#include <functional>
#include <memory>
#include <QMap>
#include <QThread>
#include <QMutex>
#include <QImage>
#include <QSize>
#include <QHash>
#include <QDateTime>
#include <QPixmap>
#include <QList>
#include <QPair>
#include <QColor>
#include <QElapsedTimer>
#include <QPointF>

enum class CmdType { Action, Toggle, Parameter };

struct AppCommand {
    QString id;
    QString name;
    QString section;
    CmdType type;
    std::function<void()> trigger;
    std::function<void(QWidget*)> showParam;
};

class QWidget;
class QSettings;
class QVBoxLayout;
class QHBoxLayout;
class QLabel;
class QPushButton;
class QTimer;
class QStatusBar;
class QComboBox;
class QCheckBox;
class QSplitter;
class QStackedWidget;
class QSpinBox;
class QSlider;
class QGroupBox;
class QTabWidget;
class QLineEdit;
class QDoubleSpinBox;
class QDialog;
class QListWidget;
class QFrame;
class QTreeWidget;
class PipelineDiagram;

enum class ColorMode { MONO_RAW, COLOR };

enum class NavItem {
    None,
    Capture,
    Pipeline,
    Diff,
    Focus,
    Snapshot,
    Presets,
    Metrics,
    Gallery
};

class ImageView : public QWidget {
    Q_OBJECT
public:
    explicit ImageView(QWidget* parent = nullptr);
    void setImage(const QImage& img);
    void setPlaceholder(const QString& text);
    void setOverlayText(const QString& text, bool rightAlign);
    void setOverlayColor(const QColor& c);
    void setColorScale(const QImage& ramp, double maxValue, const QString& title);
    void setStretch(bool stretch) { m_stretch = stretch; update(); }
    QSize targetSize(const QSize& imageSize) const;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    QImage m_image;
    QString m_placeholder;
    QString m_overlayText;
    bool m_overlayRight = false;
    bool m_stretch = false;
    QColor m_overlayColor{0xe5, 0xe2, 0xe1};
    QImage m_scaleRamp;
    double m_scaleMax = 0.0;
    QString m_scaleTitle;
};

struct FpsSample {
    std::array<double, 3> fps{};
    std::array<double, 2> lost{};
    std::array<double, 2> unused{};
    double notShown = 0.0;
};

class FpsPanel : public QWidget {
    Q_OBJECT
public:
    explicit FpsPanel(QWidget* parent = nullptr);
    void setHistory(const std::deque<FpsSample>& history, int requestedFps, int windowSeconds);
    QSize sizeHint() const override;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::deque<FpsSample> m_history;
    int m_requested = 0;
    int m_window = 30;
};

struct DiffStats {
    bool valid = false;
    double k = 1.0;
    int noiseFloor = 0;
    int clipLevel = 255;
    double gain = 1.0;
    double fullScale = 255.0;
    double maxValue = 0.0;
    double clippedBoth = 0.0;
    double clippedOne = 0.0;
    double noData = 0.0;
    double sharpRatio = 0.0;
    int psfChannel = 0;
    double psfSigma = 0.0;
};

struct KCalibration {
    QString source;
    QDateTime when;
    int frames = 0;
    int pixels = 0;
    double sigma = 0.0;
    double spread = 0.0;
    QString exposure;
    QString flatField;
    QString bayerBalance;
    QString pixelMode;
    QSize frameSize;
    std::vector<double> perFrame;
};

struct ManualAdjust {
    double tx = 0.0;
    double ty = 0.0;
    double scale = 1.0;
    double rx = 0.0;
    double ry = 0.0;
    double rz = 0.0;
    bool isIdentity() const {
        return tx == 0.0 && ty == 0.0 && scale == 1.0 &&
               rx == 0.0 && ry == 0.0 && rz == 0.0;
    }
};

struct WorkerParams {
    ColorMode colorMode = ColorMode::MONO_RAW;
    bool flipHor2 = false;
    bool flipVer2 = false;
    double motionThr = 0.05;
    int bufferSize = 8;
    bool applyBilateral = false;
    int bilateralStrength = 5;
    int noiseFloor = 15;
    int clipLevel = 254;
    int lumaRadius = 2;
};

enum FieldKind { FieldDark = 1, FieldFlat = 2 };

struct FieldFrame {
    std::array<cv::Mat, 2> mean;
    std::array<cv::Mat, 2> sigma;
    std::array<double, 2> noise{};
    QDateTime when;
    int frames = 0;
    QString exposure;
    std::array<std::array<float, 4>, 2> bayerGains{};
    QString pixels;
    bool valid() const { return !mean[0].empty() && !mean[1].empty(); }
};

struct FlatFieldStats {
    std::array<double, 2> level{};
    std::array<double, 2> gainMin{};
    std::array<double, 2> gainMax{};
    std::array<double, 2> noise{};
    std::array<double, 2> clipped{};
    std::array<int, 2> dead{};
    std::array<bool, 2> rejected{};
};

struct MetricRow {
    QString group;
    QString name;
    QString cam1;
    QString cam2;
    QString unit;
};

struct SensorMetrics {
    bool dark = false;
    bool darkSigma = false;
    double darkMean = 0.0;
    double darkSpatial = 0.0;
    double darkNoiseRms = 0.0;
    double darkNoiseMedian = 0.0;
    bool flat = false;
    bool flatSigma = false;
    bool darkSubtracted = false;
    double signalMean = 0.0;
    double gammaRms = 0.0;
    double gammaMin = 0.0;
    double gammaMax = 0.0;
    double gammaNoise = 0.0;
    double gammaCorrected = 0.0;
    qint64 pixels = 0;
    qint64 excluded = 0;
    bool ptc = false;
    double flatVar = 0.0;
    double darkVar = 0.0;
    double convGain = 0.0;
};

struct ErrorBudget {
    bool valid = false;
    bool diffView = false;
    bool psfMatched = false;
    ResidualFit fit;
    double k = 1.0;
    double sum = 0.0;
    bool electrons = false;
    double sumElectrons = 0.0;
    bool flatApplied = false;
    bool prnuKnown = false;
    std::array<double, 2> gamma{};
    double rmsPrnu = 0.0;
    bool noiseKnown = false;
    bool readKnown = false;
    double rmsNoiseFrame = 0.0;
    double rmsQuant = 0.0;
    double rmsNoise = 0.0;
    int frames = 1;
    double total = 0.0;
    double stochastic = 0.0;
    int dominant = -1;
    bool dkCalKnown = false;
    double dkCal = 0.0;
};

class GstCapture;
struct BayerStats;

class CameraWorker : public QThread {
    Q_OBJECT
public:
    CameraWorker(QObject* parent = nullptr);
    ~CameraWorker();

    bool startCameras(const std::string& pipe1, const std::string& pipe2, int w, int h, int fps);
    bool startCamerasV4L2(int id1, int id2, int w, int h, int fps);
    void stopCameras();
    void setParams(const WorkerParams& p);
    void setFlatField(const std::array<cv::Mat, 2>& gain, const std::array<cv::Mat, 2>& offset);
    void startFieldCapture(int kind, int frames);
    void cancelFieldCapture();
    int fieldCaptureProgress();

    using BayerGains = std::array<float, 4>;
    void setBayerGains(const std::array<BayerGains, 2>& gains);
    void startBayerBalance(int frames);

    qint64 processedFrames() const { return m_statProcessed.load(); }
    qint64 droppedFrames() const { return m_statDropped.load(); }
    qint64 cameraFrames(int cam) const { return m_statCam[cam].load(); }
    qint64 lostFrames(int cam) const { return m_statLost[cam].load(); }
    qint64 unusedFrames(int cam) const { return m_statUnused[cam].load(); }
    int threadId() const { return m_threadId.load(); }

signals:
    void framesProcessed(cv::Mat f1, cv::Mat f2, double focus1, double focus2, bool motion, qint64 frameCount);
    void fieldCaptured(int kind, int frames, cv::Mat sum1, cv::Mat sumSq1, cv::Mat sum2, cv::Mat sumSq2);
    void cameraError(QString msg);
    void bayerBalanceMeasured(QList<double> levels1, QList<double> levels2, double used1, double used2);

protected:
    void run() override;

private:
    void launch();
    void grabLoop(int cam);
    void accumulateField(int cam, const cv::Mat& frame);
    bool balanceWanted(int cam);
    void accumulateBayerBalance(int cam, const BayerStats& stats);
    void applyTemporalDenoise(std::array<cv::Mat, 2>& frames, int bufferSize);
    double detectMotion(const cv::Mat& frame);
    std::array<double, 2> calculateFocus(const std::array<cv::Mat, 2>& frames, bool mosaic);
    cv::Mat toWorkingFormat(const cv::Mat& frame, ColorMode mode);

    bool readFrame(int cam, cv::Mat& frame, qint64& ptsNs, BayerStats* stats);

    cv::VideoCapture m_cap1;
    cv::VideoCapture m_cap2;
#ifdef DUALCAM_HAVE_GST
    std::array<std::unique_ptr<GstCapture>, 2> m_gst;
#endif
    std::atomic<bool> m_running{false};
    std::array<QThread*, 2> m_grabbers{};

    std::mutex m_slotMutex;
    std::condition_variable m_slotCv;
    std::array<cv::Mat, 2> m_slot;
    std::array<quint64, 2> m_slotSeq{};

    QMutex m_paramMutex;
    WorkerParams m_params;
    std::array<cv::Mat, 2> m_ffGain;
    std::array<cv::Mat, 2> m_ffOffset;

    QMutex m_captureMutex;
    int m_captureKind = 0;
    int m_captureTarget = 0;
    std::array<int, 2> m_captureCount{};
    std::array<cv::Mat, 2> m_captureSum;
    std::array<cv::Mat, 2> m_captureSumSq;

    QMutex m_balanceMutex;
    std::array<BayerGains, 2> m_bayerGains{BayerGains{1, 1, 1, 1}, BayerGains{1, 1, 1, 1}};
    int m_balanceTarget = 0;
    std::array<int, 2> m_balanceCount{};
    std::array<std::array<double, 4>, 2> m_balanceSum{};
    std::array<double, 2> m_balanceCells{};
    std::array<double, 2> m_balanceAllCells{};

    cv::Ptr<cv::BackgroundSubtractorMOG2> m_bgSubtractor;
    std::array<cv::Mat, 2> m_ema;
    qint64 m_frameCount = 0;

    std::atomic<qint64> m_statProcessed{0};
    std::atomic<qint64> m_statDropped{0};
    std::array<std::atomic<qint64>, 2> m_statCam{};
    std::array<std::atomic<qint64>, 2> m_statLost{};
    std::array<std::atomic<qint64>, 2> m_statUnused{};
    double m_nominalIntervalMs = 0.0;
    std::atomic<int> m_threadId{0};

public:
    std::atomic<int> m_pendingFrames{0};
};

class ResourceMonitor;
struct ResourceStats;

struct SensorMode {
    int width = 0;
    int height = 0;
    double fps = 0.0;
};

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    MainWindow(QWidget* parent = nullptr);
    ~MainWindow();

    void initCommands();
    void showQuickTour();
    void showHelpDialog();
    void showActionsMenu();
    void applyShortcut(const QString& id, const QKeySequence& seq);
    void executeCommand(const QString& id);

    QList<AppCommand> m_commands;
    QMap<QString, QShortcut*> m_shortcuts;
    QMap<QString, QKeySequence> m_hotkeys;

protected:
    void resizeEvent(QResizeEvent* event) override;
    void closeEvent(QCloseEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    bool eventFilter(QObject* obj, QEvent* event) override;

private slots:
    void openCameras();
    void closeCameras();
    void updateView();
    void calibrateAlignment();
    void saveSnapshot();
    void toggleSheet();
    void setDiffMode(bool on);

public slots:
    void onFramesProcessed(cv::Mat f1, cv::Mat f2, double focus1, double focus2, bool motionDetected, qint64 frameCount);

private:
    void initUI();
    QString styleSheetText() const;
    QWidget* buildCaptureTab();
    QWidget* buildPipelineTab();
    QWidget* buildDiffTab();
    QWidget* buildSnapshotTab();
    QWidget* buildSettingsTab();
    QWidget* buildGalleryView();
    QWidget* buildSideNav();
    void buildAlignDialog();
    void positionFloatingButtons(bool animate = true);
    void buildFocusChart();
    QWidget* buildFocusDataPanel();
    void toggleFocusView();
    void refreshSnapshotPreview();
    void openPreviewWindow(const QString& imagePath, const QString& fileBase);
    void launchProfileViewer(const cv::Mat& img, QPoint a, QPoint b,
                             const QString& title, bool darkTheme,
                             QWidget* parent = nullptr);
    void launchSurfaceViewer(const cv::Mat& img, QRect roi,
                             const QString& title, bool darkTheme,
                             QWidget* parent = nullptr);
    void minimizeAllDialogs();
    void animateDialogEntry(QDialog* dlg, QWidget* triggerWidget, int durationMs);
    int execDialog(QDialog* dlg, QWidget* triggerWidget);
    void cameraTransition(const std::function<void()>& fn);
    void updateEccPill();
    void updateFpsPill();
    void toggleResourceHud();
    void toggleFpsHud();
    void updateResourceDisplay(const ResourceStats& st);
    QString formatResourceStats(const ResourceStats& st) const;
    void setNavItem(NavItem item);
    void toggleNavItem(NavItem item);
    void setNavExpanded(bool expanded);
    void togglePreviewMode();
    void applyNavLabels();

    void saveDiffSnapshot();
    void saveDualSnapshot(bool combined);
    void showSnapshotMenu(QListWidget* list, const QPoint& pos);
    QString buildSnapshotBaseName(const QString& prefix) const;
    ExifParams buildExifParams(const QString& mode) const;

    void displayMat(ImageView* view, const cv::Mat& mat, bool jet = false);
    double calculateFocus(const cv::Mat& frame);
    void pushWorkerParams();

    cv::Mat fuseCameras(const cv::Mat& a, const cv::Mat& b);
    cv::Mat applyDiffView(const cv::Mat& d1, const cv::Mat& d2,
                          const cv::Mat& valid1, const cv::Mat& valid2);
    void calibrateChannelBalance();
    void collectKSample();
    void stopKCalibration(const QString& message);
    void setChannelK(double k, const KCalibration& record);
    void saveKCalibration();
    void loadKCalibration(QSettings& s);
    void updateKInfo();
    QString exposureSignature() const;
    void updateDiffReadout(bool force = false);

    void startFieldCapture(int kind);
    void onFieldCaptured(int kind, int frames, cv::Mat sum1, cv::Mat sumSq1, cv::Mat sum2, cv::Mat sumSq2);
    void startBayerBalance();
    void onBayerBalanceMeasured(const QList<double>& levels1, const QList<double>& levels2,
                                double used1, double used2);
    void saveBayerBalance();
    void loadBayerBalance(QSettings& s);
    void updateBayerBalanceTip();
    std::array<CameraWorker::BayerGains, 2> appliedBayerGains() const;
    QString bayerBalanceSignature() const;
    bool framesAreMosaic() const;
    QString pixelsTag() const;
    QString kPixelsSignature() const;
    QString pixelsDescription() const;
    void setMonoPixels(int lumaRadius);
    cv::Mat snapshotImage(const cv::Mat& image) const;
    bool darkFrameUsable() const;
    void rebuildFlatField();
    void clearFlatField();
    bool flatFieldActive() const;
    QString flatFieldMismatch() const;
    QString flatFieldSignature() const;
    void updateFlatInfo();
    bool saveFlatField();
    void loadFlatField(QSettings& s);
    void fieldMaps(int cam, cv::Mat& flat, cv::Mat& dark, cv::Mat& flatSigma, cv::Mat& darkSigma,
                   bool& darkUsed) const;
    cv::Mat gammaMap(int cam, cv::Mat* live = nullptr, std::vector<double>* levels = nullptr) const;
    void updateSensorMetrics();
    QWidget* buildMetricsTab();
    bool registeredPair(cv::Mat& a, cv::Mat& b, cv::Mat& valid, bool& psfMatched, bool& diffView) const;
    void computeBudget();
    QString theoryTitle(int page) const;
    QString theoryHtml(int page) const;
    void showTheoryPage(int page);
    void refreshTheory();
    void refreshMetrics();
    std::vector<MetricRow> collectMetrics() const;
    QString metricsText() const;
    void exportMetrics();

    QStringList getLibCameraIds();
    void probeCameras();
    QSize sensorNativeSize() const;
    double sensorMaxFps(int width, int height) const;
    bool fitToSensor(int& width, int& height, int& fps) const;
    std::string makeGStreamerPipeline(const QString& cameraId, int width, int height, int fps, int camIndex = 0);
    void applyExposureControls();

    void saveSettings();
    void loadSettings();
    void savePreset(const QString& name);
    void loadPreset(const QString& name);
    void deletePreset(const QString& name);
    void refreshPresetList();
    void refreshCameraModes();

    cv::Mat buildManualHomography(const ManualAdjust& a, const cv::Size& sz) const;
    ManualAdjust& activeManualAdjust();
    void applyAdjustToWidgets();
    void applyWidgetsToAdjust();
    void resetActiveAdjust();

    static cv::Mat alignmentSignal(const cv::Mat& gray);
    static bool refineCorrespondences(const cv::Mat& sig1, const cv::Mat& sig2,
                                      std::vector<cv::Point2f>& ptsSrc,
                                      std::vector<cv::Point2f>& ptsDst,
                                      const cv::Mat& H, int halfWin, int searchRad);
    static bool eccPolish(const cv::Mat& sig1, const cv::Mat& sig2,
                          cv::Mat& warp, int motionType, int levels,
                          int iters, double eps, double& outRho);
    static double warpDisagreement(const cv::Mat& A, const cv::Mat& B, const cv::Size& sz);

    void saveAlignmentMatrix();
    void loadAlignmentMatrix();
    void invalidateAlignment(const QString& reason);

    CameraWorker* m_worker = nullptr;

    cv::Mat m_frame1;
    cv::Mat m_frame2;
    cv::Mat m_eccWarpMatrix;
    cv::Mat m_lastDiffResult;
    cv::Mat m_lastDiffIndex;
    std::vector<double> m_validKey;
    cv::Mat m_valid1;
    cv::Mat m_valid2;

    cv::Size m_alignCalibSize{0, 0};
    QString m_alignModelInfo;
    double m_alignRho = 0.0;

    bool m_camerasOpen = false;
    bool m_isAligned = false;
    bool m_isDiffMode = false;
    bool m_focusViewActive = false;
    bool m_navExpanded = true;
    bool m_previewMode = false;
    NavItem m_currentNav = NavItem::Capture;
    NavItem m_lastNonGalleryNav = NavItem::Capture;
    qint64 m_frameCount = 0;
    int m_maxHistory = 200;

    double m_lastFocus1 = 0.0;
    double m_lastFocus2 = 0.0;

    int m_bufferSize = 8;
    double m_motionThreshold = 0.05;
    bool m_motionActive = false;
    int m_noiseFloor = 15;
    double m_channelK = 1.0;
    KCalibration m_kCal;
    bool m_kProgrammatic = false;
    int m_kCalTarget = 0;
    std::vector<double> m_kCalSamples;
    std::vector<int> m_kCalPixels;
    std::vector<double> m_kCalSpreads;
    int m_clipLevel = 254;
    DiffStats m_diffStats;
    cv::Mat m_lastDiffA, m_lastDiffB, m_lastDiffValid;
    QImage m_diffScaleRamp;
    QTimer* m_diffReadoutTimer = nullptr;
    int m_bilateralStrength = 5;

    ColorMode m_colorMode = ColorMode::MONO_RAW;

    ManualAdjust m_manualAdj1;
    ManualAdjust m_manualAdj2;
    int m_activeAdjCam = 2;
    bool m_updatingAdjUI = false;

    QWidget* m_centralWidget;
    QWidget* m_videoArea;
    QStackedWidget* m_sheetStack = nullptr;
    QSplitter* m_mainSplit = nullptr;
    QSplitter* m_workSplit = nullptr;
    QStackedWidget* m_workStack = nullptr;
    QStackedWidget* m_bottomStack = nullptr;
    QWidget* m_galleryView = nullptr;
    QWidget* m_sideNav = nullptr;
    QWidget* m_navInner = nullptr;
    QPushButton* m_btnNavCollapse = nullptr;
    QPushButton* m_btnPreviewMode = nullptr;
    QPushButton* m_btnFloatingPreviewToggle = nullptr;
    QMap<NavItem, QPushButton*> m_navButtons;
    QListWidget* m_snapshotRecent = nullptr;

    QLabel* m_fpsPill = nullptr;
    QLabel* m_eccPill;
    QPushButton* m_btnGallery;
    QPushButton* m_btnHelp;
    QPushButton* m_btnHelpDocs = nullptr;

    QPushButton* m_btnExpToggle = nullptr;
    QPushButton* m_btnExpChange = nullptr;
    QLabel* m_lblExposureVals = nullptr;
    QDoubleSpinBox* m_spnGain = nullptr;
    QSpinBox* m_spnShutter = nullptr;
    QSlider* m_sldGain = nullptr;
    QSlider* m_sldShutter = nullptr;
    QDoubleSpinBox* m_spnGain2 = nullptr;
    QSpinBox* m_spnShutter2 = nullptr;
    QSlider* m_sldGain2 = nullptr;
    QSlider* m_sldShutter2 = nullptr;
    bool m_manualExposure = false;
    bool m_perCameraExposure = false;
    int m_gainQ8 = 256;
    int m_shutterUs = 10000;
    int m_gain2Q8 = 256;
    int m_shutter2Us = 10000;
    void showExposureDialog();

    QPushButton* m_btnConfigParams = nullptr;
    QMap<QString, bool> m_paramInName;
    void showFilenameParamsDialog();

    ImageView* m_view1;
    ImageView* m_view2;
    ImageView* m_resultView;
    QSplitter* m_splitter;
    QPushButton* m_btnModeToggle;
    QPushButton* m_btnFocusToggle;
    QPushButton* m_btnFabSnapshot;
    QPushButton* m_btnFabStream;
    QComboBox* m_comboCamSet;
    QLabel* m_fabStreamIcon = nullptr;
    QLabel* m_fabSnapIcon = nullptr;

    QPushButton* m_btnToggleCameras;
    QComboBox* m_comboColorMode;
    QCheckBox* m_chkFlipVer2;
    QCheckBox* m_chkFlipHor2;
    QCheckBox* m_chkStretchView;
    QCheckBox* m_chkBilateral;
    QSlider* m_bilateralSlider;
    QLabel* m_bilateralLabel;
    QCheckBox* m_chkAppendParams;
    QCheckBox* m_chkSeparateFiles = nullptr;
    QPushButton* m_btnSaveSnapshot;

    QSlider* m_bufferSlider;
    QLabel* m_bufferLabel;
    QSlider* m_motionThresholdSlider;
    QLabel* m_motionThresholdLabel;
    QCheckBox* m_chkFusion;
    QLabel* m_motionIndicator;
    QCheckBox* m_chkAlign;
    QPushButton* m_btnCalibrateAlign;
    QLabel* m_eccIndicator;
    QPushButton* m_btnOpenManualAlign;
    QCheckBox* m_chkEccPolish = nullptr;
    QCheckBox* m_chkPersistAlign = nullptr;
    QLabel* m_alignDetail = nullptr;

    QSlider* m_noiseFloorSlider;
    QLabel* m_noiseFloorLabel;
    QCheckBox* m_chkStretch;
    QPushButton* m_btnPeakIntensities;
    QLabel* m_lblPeakInfo;
    QDoubleSpinBox* m_spnChannelK = nullptr;
    QPushButton* m_btnCalibrateK = nullptr;
    QLabel* m_lblKInfo = nullptr;
    QSpinBox* m_spnClipLevel = nullptr;
    QLabel* m_lblDiffInfo = nullptr;
    QLabel* m_lblStretchGain = nullptr;

    QCheckBox* m_chkBayerBalance = nullptr;
    QPushButton* m_btnBayerBalance = nullptr;
    QComboBox* m_comboMonoPixels = nullptr;
    int m_lumaRadius = 2;
    std::array<CameraWorker::BayerGains, 2> m_bayerGains{CameraWorker::BayerGains{1, 1, 1, 1},
                                                         CameraWorker::BayerGains{1, 1, 1, 1}};
    QDateTime m_bayerBalanceWhen;
    QString m_bayerBalanceExposure;
    bool m_bayerBalancing = false;

    QCheckBox* m_chkFlatField = nullptr;
    QPushButton* m_btnFlatDark = nullptr;
    QPushButton* m_btnFlatFlat = nullptr;
    QPushButton* m_btnFlatClear = nullptr;
    QSpinBox* m_spnFlatFrames = nullptr;
    QLabel* m_lblFlatInfo = nullptr;
    FieldFrame m_ffDark;
    FieldFrame m_ffFlat;
    FlatFieldStats m_ffStats;
    std::array<cv::Mat, 2> m_ffGain;
    std::array<cv::Mat, 2> m_ffOffset;
    int m_ffCapturing = 0;
    std::array<SensorMetrics, 2> m_sensorMetrics;

    QTreeWidget* m_metricsTree = nullptr;
    QLabel* m_lblMetricsHead = nullptr;
    ErrorBudget m_budget;
    QPushButton* m_btnMetricsDark = nullptr;
    QPushButton* m_btnMetricsFlat = nullptr;
    QPushButton* m_btnTheory = nullptr;
    QWidget* m_theoryBox = nullptr;
    QLabel* m_lblTheoryTitle = nullptr;
    QLabel* m_lblTheoryPage = nullptr;
    QStackedWidget* m_theoryStack = nullptr;
    std::vector<QLabel*> m_theoryLabels;
    PipelineDiagram* m_pipeline = nullptr;
    int m_theoryPage = 0;
    QTimer* m_metricsTimer = nullptr;
    QStringList m_metricsKeys;
    ResourceStats m_lastResStats;

    QLabel* m_lblFocus1Big;
    QLabel* m_lblFocus2Big;
    QSpinBox* m_historySpinBox;
    QSlider* m_historySlider;
    QChartView* m_chartView;
    QChart* m_chart;
    QLineSeries* m_seriesCam1;
    QLineSeries* m_seriesCam2;
    QElapsedTimer m_focusChartClock;
    QList<QPointF> m_focusPending1;
    QList<QPointF> m_focusPending2;

    QWidget* m_focusDataWidget;
    QListWidget* m_snapshotPreview = nullptr;
    QLineEdit* m_snapshotNameEdit;

    QListWidget* m_presetList;
    QLineEdit* m_presetNameEdit;
    QPushButton* m_btnSavePreset;
    QPushButton* m_btnLoadPreset;
    QPushButton* m_btnDeletePreset;

    QDialog* m_alignDialog;
    QComboBox* m_comboAdjCam;
    QSlider* m_sldAdjTx; QDoubleSpinBox* m_spnAdjTx;
    QSlider* m_sldAdjTy; QDoubleSpinBox* m_spnAdjTy;
    QSlider* m_sldAdjScale; QDoubleSpinBox* m_spnAdjScale;
    QSlider* m_sldAdjRx; QDoubleSpinBox* m_spnAdjRx;
    QSlider* m_sldAdjRy; QDoubleSpinBox* m_spnAdjRy;
    QSlider* m_sldAdjRz; QDoubleSpinBox* m_spnAdjRz;
    QPushButton* m_btnResetAdj;

    int m_animSpeedMs = 220;
    bool m_animSidebarEnabled = true;
    bool m_animFABsEnabled = true;
    bool m_animBottomPanelEnabled = true;
    bool m_animTabsEnabled = true;
    bool m_animDialogsEnabled = true;

    QStatusBar* m_statusBar;

    std::thread m_calibThread;
    std::atomic<bool> m_calibrating{false};

    QStringList m_libCameraIds;
    std::vector<std::vector<SensorMode>> m_sensorModes;
    int m_requestedFps = 0;
    QTimer* m_exposureRestartTimer = nullptr;
    bool m_cameraTransition = false;
    bool m_libcameraSession = false;

    struct Thumbnail { QDateTime modified; qint64 size = 0; QPixmap pixmap; };
    QHash<QString, Thumbnail> m_thumbnails;

    ResourceMonitor* m_resMonitor = nullptr;
    QLabel* m_resPill = nullptr;
    QFrame* m_resHud = nullptr;
    QLabel* m_resHudText = nullptr;
    bool m_resHudVisible = false;
    qint64 m_displayedFrames = 0;
    std::array<double, 2> m_camFps{-1.0, -1.0};
    FpsPanel* m_fpsHud = nullptr;
    bool m_fpsHudVisible = false;
    std::deque<FpsSample> m_fpsHistory;
};

#endif
