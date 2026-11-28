#include "pipeline_diagram.h"

#include <QPainter>
#include <QPainterPath>
#include <QFontMetrics>

#include <algorithm>
#include <cmath>

static constexpr int kBoxW = 250;
static constexpr int kBoxH = 116;
static constexpr int kGapX = 34;
static constexpr int kGapY = 40;
static constexpr int kMargin = 12;
static constexpr int kBandH = 22;

PipelineDiagram::PipelineDiagram(QWidget* parent) : QWidget(parent)
{
    QSizePolicy sp(QSizePolicy::Expanding, QSizePolicy::Preferred);
    sp.setHeightForWidth(true);
    setSizePolicy(sp);
}

void PipelineDiagram::setStages(const std::vector<Stage>& stages)
{
    m_stages = stages;
    updateGeometry();
    update();
}

void PipelineDiagram::setColors(const QColor& text, const QColor& dim, const QColor& accent, const QColor& box,
                                const QColor& border)
{
    m_text = text;
    m_dim = dim;
    m_accent = accent;
    m_box = box;
    m_border = border;
    update();
}

int PipelineDiagram::columnsFor(int width) const
{
    return std::max(1, (width - 2 * kMargin + kGapX) / (kBoxW + kGapX));
}

int PipelineDiagram::heightForWidth(int width) const
{
    const int cols = columnsFor(width);
    const int rows = (int(m_stages.size()) + cols - 1) / cols;
    return 2 * kMargin + rows * (kBandH + kBoxH) + std::max(0, rows - 1) * kGapY;
}

QSize PipelineDiagram::sizeHint() const
{
    const int w = 4 * kBoxW + 3 * kGapX + 2 * kMargin;
    return QSize(w, heightForWidth(w));
}

void PipelineDiagram::paintEvent(QPaintEvent*)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const int cols = columnsFor(width());
    const int used = std::min<int>(cols, int(m_stages.size()));
    const int totalW = used * kBoxW + std::max(0, used - 1) * kGapX;
    const int left = std::max(kMargin, (width() - totalW) / 2);

    auto boxRect = [&](int i) {
        const int row = i / cols;
        int col = i % cols;
        if (row % 2 == 1) col = cols - 1 - col;
        const int x = left + col * (kBoxW + kGapX);
        const int y = kMargin + row * (kBandH + kBoxH + kGapY) + kBandH;
        return QRect(x, y, kBoxW, kBoxH);
    };

    const QStringList sans{"IBM Plex Sans", "Segoe UI", "DejaVu Sans"};
    QFont titleFont;
    titleFont.setFamilies(sans);
    titleFont.setStyleHint(QFont::SansSerif);
    titleFont.setBold(true);
    titleFont.setPointSizeF(10.0);
    QFont formulaFont;
    formulaFont.setFamilies({"IBM Plex Math", "Cambria Math", "STIX Two Math", "DejaVu Serif"});
    formulaFont.setStyleHint(QFont::Serif);
    formulaFont.setPointSizeF(10.5);
    QFont small;
    small.setFamilies(sans);
    small.setStyleHint(QFont::SansSerif);
    small.setPointSizeF(8.5);

    auto arrowHead = [&](QPointF tip, QPointF from) {
        const double a = std::atan2(tip.y() - from.y(), tip.x() - from.x());
        const double s = 7.0;
        QPainterPath head;
        head.moveTo(tip);
        head.lineTo(tip.x() - s * std::cos(a - 0.4), tip.y() - s * std::sin(a - 0.4));
        head.lineTo(tip.x() - s * std::cos(a + 0.4), tip.y() - s * std::sin(a + 0.4));
        head.closeSubpath();
        p.fillPath(head, m_dim);
    };

    p.setPen(QPen(m_dim, 1.4));
    for (int i = 0; i + 1 < int(m_stages.size()); ++i) {
        const QRect a = boxRect(i), b = boxRect(i + 1);
        if (a.y() == b.y()) {
            const bool right = b.x() > a.x();
            const QPointF from(right ? a.right() : a.left(), a.center().y());
            const QPointF to(right ? b.left() : b.right(), b.center().y());
            p.drawLine(from, to);
            arrowHead(to, from);
        } else {
            const QPointF from(a.center().x(), a.bottom());
            const QPointF to(b.center().x(), b.top() - kBandH);
            p.drawLine(from, to);
            arrowHead(to, from);
        }
    }

    QString lastBand;
    for (int i = 0; i < int(m_stages.size()); ++i) {
        const Stage& s = m_stages[i];
        const QRect r = boxRect(i);
        if (s.band != lastBand || i % cols == 0) {
            p.setFont(small);
            p.setPen(s.band != lastBand ? m_accent : m_dim);
            p.drawText(QRect(r.x(), r.y() - kBandH, r.width(), kBandH), Qt::AlignLeft | Qt::AlignVCenter,
                       s.band.toUpper());
            lastBand = s.band;
        }
        p.setPen(QPen(s.measured.isEmpty() ? m_border : m_accent, s.measured.isEmpty() ? 1.0 : 1.6));
        p.setBrush(m_box);
        p.drawRoundedRect(QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7);

        const QRect inner = r.adjusted(9, 6, -9, -6);
        p.setFont(titleFont);
        p.setPen(s.active ? m_text : m_dim);
        const int th = QFontMetrics(titleFont).height();
        p.drawText(QRect(inner.x(), inner.y(), inner.width(), th), Qt::AlignLeft | Qt::AlignVCenter,
                   s.active ? s.title : s.title + "  (off)");
        p.setFont(formulaFont);
        p.setPen(s.active ? m_text : m_dim);
        const int fh = QFontMetrics(formulaFont).height();
        p.drawText(QRect(inner.x(), inner.y() + th + 3, inner.width(), 2 * fh),
                   Qt::AlignLeft | Qt::AlignTop | Qt::TextWordWrap, s.formula);
        p.setFont(small);
        const int sh = QFontMetrics(small).height();
        if (!s.measured.isEmpty()) {
            p.setPen(m_accent);
            p.drawText(QRect(inner.x(), inner.bottom() - sh + 1, inner.width(), sh), Qt::AlignLeft | Qt::AlignVCenter,
                       "▸ " + s.measured);
        } else if (!s.note.isEmpty()) {
            p.setPen(m_dim);
            p.drawText(QRect(inner.x(), inner.bottom() - sh + 1, inner.width(), sh), Qt::AlignLeft | Qt::AlignVCenter,
                       s.note);
        }
    }
}
