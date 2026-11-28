#include <QApplication>
#include <QScreen>
#include <QIcon>
#include <QFont>
#include <QFontDatabase>
#include "mainwindow.h"

int main(int argc, char* argv[])
{
    QCoreApplication::setAttribute(Qt::AA_ShareOpenGLContexts, true);

    QApplication app(argc, argv);
    app.setWindowIcon(QIcon(":/icon.ico"));
    for (const char* face : {"Regular", "Italic", "Medium", "SemiBold", "Bold"})
        QFontDatabase::addApplicationFont(QString(":/fonts/IBMPlexSans-%1.ttf").arg(face));
    QFontDatabase::addApplicationFont(":/fonts/IBMPlexMath-Regular.otf");
    QFont font;
    font.setFamilies({"IBM Plex Sans", "Segoe UI", "DejaVu Sans"});
    font.setStyleHint(QFont::SansSerif);
    font.setPointSizeF(9.5);
    app.setFont(font);

    MainWindow w;
    w.setWindowTitle("DualCam");

    QScreen* screen = QApplication::primaryScreen();
    QSize screenSize = screen->availableSize();
    if (screenSize.width() <= 1024) {
        w.showMaximized();
    } else {
        w.resize(std::min(1280, screenSize.width()), std::min(800, screenSize.height()));
        w.show();
    }

    return app.exec();
}
