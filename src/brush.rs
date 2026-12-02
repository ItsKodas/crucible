//! Brush geometry: the area a tool acts on. A brush is a circle, square or triangle of some
//! radius around the cursor; a line is that brush swept from one point to another; an area
//! is a rectangle between two corners.

use glam::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Circle,
    Square,
    Triangle,
}

impl Shape {
    pub const ALL: [Shape; 3] = [Shape::Circle, Shape::Square, Shape::Triangle];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Circle => "Circle",
            Shape::Square => "Square",
            Shape::Triangle => "Triangle",
        }
    }

    /// The next shape (Tab cycles through them).
    pub fn next(self) -> Shape {
        match self {
            Shape::Circle => Shape::Square,
            Shape::Square => Shape::Triangle,
            Shape::Triangle => Shape::Circle,
        }
    }

    /// Corners of the shape at `c` with radius `r` (none for a circle). The square's half
    /// width is `r`; the triangle points up and is inscribed in the circle of radius `r`.
    pub fn corners(self, c: Vec2, r: f32) -> Vec<Vec2> {
        match self {
            Shape::Circle => Vec::new(),
            Shape::Square => vec![c + Vec2::new(-r, -r), c + Vec2::new(r, -r), c + Vec2::new(r, r), c + Vec2::new(-r, r)],
            Shape::Triangle => {
                let s = 3f32.sqrt() * 0.5 * r;
                vec![c + Vec2::new(0.0, -r), c + Vec2::new(s, 0.5 * r), c + Vec2::new(-s, 0.5 * r)]
            }
        }
    }
}

/// Where a tool acts.
#[derive(Clone, Debug)]
pub enum Area {
    /// The brush at one spot.
    Brush { c: Vec2, r: f32, shape: Shape },
    /// The brush swept along a straight line.
    Line { a: Vec2, b: Vec2, r: f32, shape: Shape },
    /// A rectangle between two corners (in any order).
    Rect { a: Vec2, b: Vec2 },
}

impl Area {
    pub fn circle(c: Vec2, r: f32) -> Self {
        Area::Brush { c, r, shape: Shape::Circle }
    }

    /// Bounding box (min, max).
    pub fn bounds(&self) -> (Vec2, Vec2) {
        match *self {
            Area::Brush { c, r, .. } => (c - Vec2::splat(r), c + Vec2::splat(r)),
            Area::Line { a, b, r, .. } => (a.min(b) - Vec2::splat(r), a.max(b) + Vec2::splat(r)),
            Area::Rect { a, b } => (a.min(b), a.max(b)),
        }
    }

    /// The point a drag pulls towards.
    pub fn centre(&self) -> Vec2 {
        match *self {
            Area::Brush { c, .. } => c,
            Area::Line { a, b, .. } | Area::Rect { a, b } => (a + b) * 0.5,
        }
    }

    /// The outline, as a closed polygon (for circles, a polygon approximation).
    pub fn outline(&self) -> Vec<Vec2> {
        let ring = |c: Vec2, r: f32| -> Vec<Vec2> {
            (0..40).map(|k| c + Vec2::from_angle(k as f32 / 40.0 * std::f32::consts::TAU) * r).collect()
        };
        match *self {
            Area::Brush { c, r, shape: Shape::Circle } => ring(c, r),
            Area::Brush { c, r, shape } => shape.corners(c, r),
            Area::Line { a, b, r, shape } => {
                let mut pts = if shape == Shape::Circle { ring(a, r) } else { shape.corners(a, r) };
                pts.extend(if shape == Shape::Circle { ring(b, r) } else { shape.corners(b, r) });
                convex_hull(pts)
            }
            Area::Rect { a, b } => {
                let (lo, hi) = (a.min(b), a.max(b));
                vec![lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)]
            }
        }
    }

    pub fn contains(&self, p: Vec2) -> bool {
        match *self {
            Area::Brush { c, r, shape: Shape::Circle } => p.distance_squared(c) <= r * r,
            Area::Line { a, b, r, shape: Shape::Circle } => segment_distance(p, a, b) <= r,
            Area::Rect { a, b } => {
                let (lo, hi) = (a.min(b), a.max(b));
                p.cmpge(lo).all() && p.cmple(hi).all()
            }
            _ => inside_convex(&self.outline(), p),
        }
    }

    /// How strongly the tool acts at `p` (1 at the middle, fading to 0.3 at the edge of a
    /// brush or line; 1 everywhere in a rectangle). Used by heating.
    pub fn strength(&self, p: Vec2) -> f32 {
        match *self {
            Area::Brush { c, r, .. } => 1.0 - 0.7 * (p.distance(c) / r).min(1.0),
            Area::Line { a, b, r, .. } => 1.0 - 0.7 * (segment_distance(p, a, b) / r).min(1.0),
            Area::Rect { .. } => 1.0,
        }
    }
}

fn segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = if ab.length_squared() > 1e-12 { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
    p.distance(a + ab * t)
}

/// Andrew's monotone chain; returns the hull in counter-clockwise order (in y-down terms,
/// whichever way it winds; `inside_convex` accepts either).
fn convex_hull(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut hull: Vec<Vec2> = Vec::with_capacity(pts.len() * 2);
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &Vec2>> = if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
        for &p in iter {
            while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

/// Point in a convex polygon of either winding.
fn inside_convex(poly: &[Vec2], p: Vec2) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut sign = 0.0f32;
    for k in 0..poly.len() {
        let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
        let s = (b - a).perp_dot(p - a);
        if s.abs() < 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = s.signum();
        } else if s.signum() != sign {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_cycles_circle_square_triangle() {
        assert_eq!(Shape::Circle.next(), Shape::Square);
        assert_eq!(Shape::Square.next(), Shape::Triangle);
        assert_eq!(Shape::Triangle.next(), Shape::Circle);
    }

    #[test]
    fn brush_shapes_cover_the_right_points() {
        let c = Vec2::new(10.0, 10.0);
        let circle = Area::Brush { c, r: 5.0, shape: Shape::Circle };
        let square = Area::Brush { c, r: 5.0, shape: Shape::Square };
        let tri = Area::Brush { c, r: 5.0, shape: Shape::Triangle };
        // A corner of the square is outside the circle.
        let corner = c + Vec2::new(4.5, 4.5);
        assert!(square.contains(corner) && !circle.contains(corner));
        assert!(!square.contains(c + Vec2::new(5.5, 0.0)));
        // The triangle points up (y down): its tip is above the centre, its base below.
        assert!(tri.contains(c + Vec2::new(0.0, -4.0)));
        assert!(tri.contains(c + Vec2::new(3.0, 2.0)));
        assert!(!tri.contains(c + Vec2::new(4.0, -3.0)));
        for a in [&circle, &square, &tri] {
            assert!(a.contains(c));
        }
    }

    #[test]
    fn a_line_covers_the_brush_swept_between_its_ends() {
        let (a, b) = (Vec2::new(0.0, 0.0), Vec2::new(40.0, 0.0));
        for shape in Shape::ALL {
            let line = Area::Line { a, b, r: 3.0, shape };
            assert!(line.contains(Vec2::new(20.0, 0.0)), "{shape:?} middle");
            assert!(line.contains(Vec2::new(20.0, 1.0)), "{shape:?} near middle");
            assert!(!line.contains(Vec2::new(20.0, 5.0)), "{shape:?} beside");
            assert!(!line.contains(Vec2::new(50.0, 0.0)), "{shape:?} past the end");
        }
        // A diagonal square line covers its swept corners too.
        let diag = Area::Line { a, b: Vec2::new(20.0, 20.0), r: 2.0, shape: Shape::Square };
        assert!(diag.contains(Vec2::new(10.0, 10.0)));
        assert!(diag.contains(Vec2::new(21.5, 21.5)));
        assert!(!diag.contains(Vec2::new(0.0, 15.0)));
    }

    #[test]
    fn an_area_is_the_rectangle_between_its_corners_in_any_order() {
        let r = Area::Rect { a: Vec2::new(30.0, 5.0), b: Vec2::new(10.0, 25.0) };
        assert!(r.contains(Vec2::new(20.0, 15.0)));
        assert!(r.contains(Vec2::new(10.0, 25.0)));
        assert!(!r.contains(Vec2::new(31.0, 15.0)));
        assert_eq!(r.bounds(), (Vec2::new(10.0, 5.0), Vec2::new(30.0, 25.0)));
    }
}
