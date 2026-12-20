//! [`LiveDepthWindow`]: `video depth live`'s preview window.

use bunsen::errors::{
    BunsenBlame,
    BunsenError,
    BunsenResult,
};
use image::RgbImage;
use minifb::{
    Key,
    ScaleMode,
    Window,
    WindowOptions,
};

use crate::video::{
    LiveDepthControl,
    LiveDepthSink,
    LiveDepthStatus,
};

/// A preview window that shows a live run's pictures (`minifb`), its title
/// the run's and the pictures a second.
///
/// It can be resized; the picture keeps its aspect ratio. Closing it, or
/// Esc, stops the run. It is drawn only when a picture comes, on the thread
/// that opened it.
pub struct LiveDepthWindow {
    window: Window,
    title: String,
    pixels: Vec<u32>,
}

impl LiveDepthWindow {
    /// Opens a window titled `title`, of `[height, width]` pixels.
    ///
    /// # Errors
    /// [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported)/
    /// [`Environment`](bunsen::errors::BunsenBlame::Environment) when no
    /// window opens: on Linux, no X11 display (`DISPLAY`; a Wayland session's
    /// Xwayland), or no `libX11`.
    pub fn try_open(
        title: &str,
        [height, width]: [usize; 2],
    ) -> BunsenResult<Self> {
        let window = Window::new(
            title,
            width,
            height,
            WindowOptions {
                resize: true,
                scale_mode: ScaleMode::AspectRatioStretch,
                ..WindowOptions::default()
            },
        )
        .map_err(|e| {
            BunsenError::unsupported(format!("the preview window does not open: {e}"))
                .with_blame(BunsenBlame::Environment)
                .with_help(
                    "a preview window needs a display: on Linux, an X11 one (`DISPLAY`), or a \
                     Wayland session's Xwayland",
                )
        })?;
        Ok(Self {
            window,
            title: title.to_string(),
            pixels: Vec::new(),
        })
    }

    /// The title with the run's `status`: the pictures a second, once known.
    pub fn status_title(
        title: &str,
        status: &LiveDepthStatus,
    ) -> String {
        match status.rate {
            Some(rate) => format!("{title}, {rate:.1} fps"),
            None => title.to_string(),
        }
    }
}

/// `picture`'s pixels as `0RGB` words, row by row, into `pixels`.
pub fn rgb_to_0rgb(
    picture: &RgbImage,
    pixels: &mut Vec<u32>,
) {
    pixels.clear();
    pixels.extend(
        picture
            .pixels()
            .map(|p| u32::from_be_bytes([0, p.0[0], p.0[1], p.0[2]])),
    );
}

impl LiveDepthSink for LiveDepthWindow {
    fn try_show(
        &mut self,
        picture: &RgbImage,
        status: &LiveDepthStatus,
    ) -> BunsenResult<LiveDepthControl> {
        if !self.window.is_open() || self.window.is_key_down(Key::Escape) {
            return Ok(LiveDepthControl::Stop);
        }
        rgb_to_0rgb(picture, &mut self.pixels);
        self.window
            .set_title(&Self::status_title(&self.title, status));
        self.window
            .update_with_buffer(
                &self.pixels,
                picture.width() as usize,
                picture.height() as usize,
            )
            .map_err(|e| BunsenError::sys(format!("the preview window does not draw: {e}")))?;
        Ok(
            if self.window.is_open() && !self.window.is_key_down(Key::Escape) {
                LiveDepthControl::Continue
            } else {
                LiveDepthControl::Stop
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    /// Each pixel to `0RGB`, row by row; the buffer reused.
    #[test]
    fn test_rgb_to_0rgb() {
        let mut picture = RgbImage::new(3, 2);
        picture.put_pixel(0, 0, Rgb([0x12, 0x34, 0x56]));
        picture.put_pixel(2, 1, Rgb([0xff, 0x00, 0x80]));
        let mut pixels = vec![7; 10];
        rgb_to_0rgb(&picture, &mut pixels);
        assert_eq!(pixels, [0x0012_3456, 0, 0, 0, 0, 0x00ff_0080]);
    }

    /// The title, with the rate once there is one.
    #[test]
    fn test_status_title() {
        let mut status = LiveDepthStatus::default();
        assert_eq!(LiveDepthWindow::status_title("vda", &status), "vda");
        status.rate = Some(12.345);
        assert_eq!(
            LiveDepthWindow::status_title("vda", &status),
            "vda, 12.3 fps"
        );
    }
}
