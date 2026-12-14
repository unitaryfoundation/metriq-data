function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}
function overlap(a, b) {
    const w = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
    const h = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
    return Math.max(0, w) * Math.max(0, h);
}
export function placeDeviceLabels(runs, xScale, yScale, width, height, fontSize) {
    const labels = runs.map(() => ({ x: 0, y: 0, visible: false, leaderX: 0, leaderY: 0, leader: false }));
    if (width <= 0 || height < fontSize || fontSize <= 0)
        return labels;
    const points = runs.map((run, index) => ({
        index,
        x: xScale(new Date(run.timestamp).getTime()),
        y: yScale(run.metricValue),
        textWidth: Math.min(width, run.deviceLabelWidth),
    })).filter(p => p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height && p.textWidth > 0);
    // Place wider names first. Reserve every dot before placing the first label.
    points.sort((a, b) => b.textWidth - a.textWidth);
    const occupied = points.map(p => ({ x: p.x - 5, y: p.y - 5, width: 10, height: 10 }));
    const gap = 7;
    const padding = 2;
    for (const p of points) {
        let bestOverlap = Infinity;
        let bestDistance = Infinity;
        const label = labels[p.index];
        const box = { x: 0, y: 0, width: p.textWidth, height: fontSize };
        const xs = [p.x + gap, p.x - p.textWidth - gap, p.x - p.textWidth / 2];
        const ys = [p.y - fontSize / 2];
        for (let offset = Math.max(gap, fontSize / 2 + padding); offset < height + gap; offset += fontSize + padding) {
            ys.push(p.y - offset - fontSize, p.y + offset);
        }
        for (const y of ys) {
            box.y = clamp(y, 0, height - fontSize);
            for (const x of xs) {
                box.x = clamp(x, 0, width - p.textWidth);
                const area = occupied.reduce((sum, other) => sum + overlap(box, other), 0);
                const leaderX = clamp(p.x, box.x, box.x + p.textWidth);
                const leaderY = clamp(p.y, box.y, box.y + fontSize);
                const distance = Math.hypot(leaderX - p.x, leaderY - p.y);
                if (area > bestOverlap || (area === bestOverlap && distance >= bestDistance))
                    continue;
                bestOverlap = area;
                bestDistance = distance;
                Object.assign(label, { x: box.x, y: box.y, visible: true, leaderX, leaderY, leader: distance > gap + 2 });
            }
        }
        occupied.push({ x: label.x - padding, y: label.y - padding,
            width: p.textWidth + 2 * padding, height: fontSize + 2 * padding });
    }
    return labels;
}
