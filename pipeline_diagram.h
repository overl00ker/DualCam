#ifndef PIPELINE_DIAGRAM_H
#define PIPELINE_DIAGRAM_H

#include <QWidget>
#include <QString>
#include <QColor>
#include <vector>

class PipelineDiagram : public QWidget {
public:
    struct Stage {
        QString band;
        QString title;
        QString formula;
        QString note;
        QString measured;
        bool active = true;
    };

    explicit PipelineDiagram(QWidget* parent = nullptr);
    void setStages(const std::vector<Stage>& stages);
    void setColors(const QColor& text, const QColor& dim, const QColor& accent, const QColor& box, const QColor& border);
    QSize sizeHint() const override;
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    int columnsFor(int width) const;

    std::vector<Stage> m_stages;
    QColor m_text{0xf2, 0xef, 0xee};
    QColor m_dim{0x8a, 0x87, 0x84};
    QColor m_accent{0xd4, 0x56, 0x4a};
    QColor m_box{0x1a, 0x1a, 0x1a};
    QColor m_border{0x40, 0x40, 0x40};
};

#endif
