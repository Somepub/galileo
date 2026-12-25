use galileo_types::cartesian::{CartesianPoint2d, Point2};
use web_time::SystemTime;

use crate::control::{
    EventPropagation, MouseButton, MouseButtonState, MouseButtonsState, MouseEvent, RawUserEvent,
    TouchEvent, TouchId, UserEvent, UserEventHandler,
};
use crate::map::Map;

const MOUSE_DRAG_THRESHOLD: f64 = 3.0;
const TOUCH_SLOP: f64 = 10.0;
const MIN_PINCH_DISTANCE: f64 = 1.0;
const CLICK_TIMEOUT: web_time::Duration = web_time::Duration::from_millis(200);
const TOUCH_TAP_TIMEOUT: web_time::Duration = web_time::Duration::from_millis(450);
const DBL_CLICK_TIMEOUT: web_time::Duration = web_time::Duration::from_millis(500);

struct TouchInfo {
    id: TouchId,
    press_position: Point2,
    start_position: Point2,
    start_time: SystemTime,
    prev_position: Point2,
}

/// Stores input state, converts [`RawUserEvent`] into [`UserEvent`] and manages a list of event handlers.
///
/// When an even is called, the `EventProcessor` will go through event handlers one by one until a handler returns
/// [`EventPropagation::Consume`] or [`EventPropagation::Stop`]. At this point the event is considered to be handled.
pub struct EventProcessor {
    handlers: Vec<Box<dyn UserEventHandler>>,
    pointer_position: Point2,
    pointer_pressed_position: Point2,
    touches: Vec<TouchInfo>,
    touch_gesture_was_multitouch: bool,
    pinch_anchor_touch: Option<TouchId>,
    pinch_needs_baseline: bool,
    single_touch_needs_baseline: bool,

    buttons_state: MouseButtonsState,

    last_pressed_time: SystemTime,
    last_click_time: SystemTime,

    drag_target: Option<usize>,
}

impl Default for EventProcessor {
    fn default() -> Self {
        Self {
            handlers: vec![],
            pointer_position: Default::default(),
            pointer_pressed_position: Default::default(),
            touches: Vec::new(),
            touch_gesture_was_multitouch: false,
            pinch_anchor_touch: None,
            pinch_needs_baseline: false,
            single_touch_needs_baseline: false,
            buttons_state: Default::default(),
            last_pressed_time: SystemTime::UNIX_EPOCH,
            last_click_time: SystemTime::UNIX_EPOCH,
            drag_target: None,
        }
    }
}

impl EventProcessor {
    /// Adds a new handler to the end of the handler list.
    pub fn add_handler(&mut self, handler: impl UserEventHandler + 'static) {
        self.handlers.push(Box::new(handler));
    }

    /// Adds a new handler to the end of the handler list.
    pub fn add_handler_boxed(&mut self, handler: Box<dyn UserEventHandler>) {
        self.handlers.push(handler);
    }

    /// Returns true if the processor is currently tracking dragging by the pointer.
    pub fn is_dragging(&self) -> bool {
        self.drag_target.is_some()
    }

    /// Returns true while any mouse button known to the processor is held down.
    ///
    /// This can be true before a drag crosses its movement threshold. Input adapters should keep
    /// forwarding pointer events while this is true so a release outside their surface is not
    /// lost and the button state cannot become stuck.
    pub fn is_pointer_down(&self) -> bool {
        self.buttons_state.left == MouseButtonState::Pressed
            || self.buttons_state.middle == MouseButtonState::Pressed
            || self.buttons_state.right == MouseButtonState::Pressed
    }

    /// Returns true while at least one direct-touch contact is active.
    pub fn has_active_touches(&self) -> bool {
        !self.touches.is_empty()
    }

    /// Number of direct-touch contacts currently tracked.
    pub fn active_touch_count(&self) -> usize {
        self.touches.len()
    }

    /// Moves tracked touch contacts to the given positions without emitting user events.
    ///
    /// Input adapters call this when they resume forwarding touch moves after a gap, so that
    /// gesture math starts from where the contacts actually are rather than from where they were
    /// last seen.
    pub fn sync_touch_positions(&mut self, positions: &[TouchEvent]) {
        for moved in positions {
            if let Some(touch) = self
                .touches
                .iter_mut()
                .find(|tracked| tracked.id == moved.touch_id)
            {
                touch.start_position = moved.position;
                touch.prev_position = moved.position;
            }
        }
    }

    /// Drops any held pointer button and in-progress pointer drag without emitting user events.
    ///
    /// Input adapters call this when the pointer stream they forward is taken over by another
    /// stream mid-gesture, so a press whose release will never arrive cannot stay held.
    pub fn cancel_pointer_input(&mut self) {
        self.buttons_state.left = MouseButtonState::Released;
        self.buttons_state.middle = MouseButtonState::Released;
        self.buttons_state.right = MouseButtonState::Released;
        if let Some(owner) = self.drag_target.take() {
            self.handlers[owner].cancel_drag();
        }
        self.pointer_pressed_position = self.pointer_position;
    }

    /// Abort the gesture without synthesizing a click or committing a drag.
    pub fn cancel_input(&mut self) {
        self.cancel_pointer_input();
        self.touches.clear();
        self.touch_gesture_was_multitouch = false;
        self.pinch_anchor_touch = None;
        self.pinch_needs_baseline = false;
        self.single_touch_needs_baseline = false;
        self.last_pressed_time = SystemTime::UNIX_EPOCH;
        self.last_click_time = SystemTime::UNIX_EPOCH;
    }

    /// Handles the event.
    pub fn handle(&mut self, event: RawUserEvent, map: &mut Map) {
        if let Some(user_events) = self.process(event) {
            for user_event in user_events {
                log::trace!("Handling user event: {user_event:?}");

                let mut drag_start_target = None;

                for (index, handler) in self.handlers.iter_mut().enumerate() {
                    if matches!(user_event, UserEvent::Drag(..) | UserEvent::DragEnded(..)) {
                        if let Some(target) = &self.drag_target {
                            if index != *target {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    }

                    match handler.handle(&user_event, map) {
                        EventPropagation::Propagate => {}
                        EventPropagation::Stop => break,
                        EventPropagation::Consume => {
                            if let UserEvent::DragStarted(..) = user_event {
                                drag_start_target = Some(index);
                            }

                            break;
                        }
                    }
                }

                if drag_start_target.is_some() {
                    self.drag_target = drag_start_target;
                }

                if matches!(user_event, UserEvent::DragEnded(..)) {
                    self.drag_target = None;
                }
            }
        }
    }

    fn process(&mut self, event: RawUserEvent) -> Option<Vec<UserEvent>> {
        let now = SystemTime::now();
        match event {
            RawUserEvent::ButtonPressed(button) => {
                self.buttons_state.set_pressed(button);
                self.last_pressed_time = now;
                self.pointer_pressed_position = self.pointer_position;

                Some(vec![UserEvent::ButtonPressed(
                    button,
                    self.get_mouse_event(),
                )])
            }
            RawUserEvent::ButtonReleased(button) => {
                self.buttons_state.set_released(button);
                let mut events = vec![UserEvent::ButtonReleased(button, self.get_mouse_event())];

                let stayed_within_click_distance = self
                    .pointer_position
                    .taxicab_distance(&self.pointer_pressed_position)
                    <= MOUSE_DRAG_THRESHOLD;

                if stayed_within_click_distance
                    && (now.duration_since(self.last_pressed_time)).unwrap_or_default()
                        < CLICK_TIMEOUT
                {
                    events.push(UserEvent::Click(button, self.get_mouse_event()));

                    if (now.duration_since(self.last_click_time)).unwrap_or_default()
                        < DBL_CLICK_TIMEOUT
                    {
                        events.push(UserEvent::DoubleClick(button, self.get_mouse_event()));
                    }

                    self.last_click_time = now;
                }

                if self.drag_target.is_some() {
                    events.push(UserEvent::DragEnded(button, self.get_mouse_event()));
                }

                Some(events)
            }
            RawUserEvent::PointerMoved(position) => {
                let prev_position = self.pointer_position;
                self.pointer_position = position;

                let mut events = vec![UserEvent::PointerMoved(self.get_mouse_event())];
                if let Some(button) = self.buttons_state.single_pressed() {
                    let mut is_dragging = self.drag_target.is_some();
                    if self.drag_target.is_none()
                        && position.taxicab_distance(&self.pointer_pressed_position)
                            > MOUSE_DRAG_THRESHOLD
                    {
                        events.push(UserEvent::DragStarted(
                            button,
                            self.get_mouse_event_pos(self.pointer_pressed_position),
                        ));

                        is_dragging = true;
                    }

                    if is_dragging {
                        events.push(UserEvent::Drag(
                            button,
                            self.pointer_position - prev_position,
                            self.get_mouse_event(),
                        ));
                    }
                }

                Some(events)
            }
            RawUserEvent::Scroll(delta) => {
                Some(vec![UserEvent::Scroll(delta, self.get_mouse_event())])
            }
            RawUserEvent::TouchStart(touch) => {
                self.cancel_pointer_input();
                for i in 0..self.touches.len() {
                    if self.touches[i].id == touch.touch_id {
                        // This should never happen, but in case it does, we don't wont a touch to be stuck here forever
                        self.touches.remove(i);
                        break;
                    }
                }

                self.touches.push(TouchInfo {
                    id: touch.touch_id,
                    press_position: touch.position,
                    start_position: touch.position,
                    start_time: now,
                    prev_position: touch.position,
                });

                if self.touches.len() == 1 {
                    self.single_touch_needs_baseline = true;
                } else {
                    self.single_touch_needs_baseline = false;
                    self.touch_gesture_was_multitouch = true;
                    if self.touches.len() == 2 {
                        self.pinch_anchor_touch = None;
                        self.pinch_needs_baseline = true;
                    }
                }

                None
            }
            RawUserEvent::TouchMove(touch) => self.process_touch_moves(&[touch]),
            RawUserEvent::TouchMoveBatch(touches) => self.process_touch_moves(&touches),
            RawUserEvent::TouchEnd(touch) => {
                let mut events = vec![];
                let was_only_touch = self.touches.len() == 1;
                let tap_position = self
                    .touches
                    .iter()
                    .find(|tracked| tracked.id == touch.touch_id)
                    .and_then(|tracked| {
                        (was_only_touch
                            && !self.touch_gesture_was_multitouch
                            && self.drag_target.is_none()
                            && (touch.position - tracked.start_position).magnitude() <= TOUCH_SLOP
                            && now.duration_since(tracked.start_time).unwrap_or_default()
                                < TOUCH_TAP_TIMEOUT)
                            .then_some(tracked.press_position)
                    });

                self.touches.retain(|tracked| tracked.id != touch.touch_id);
                if self.touches.len() < 2 {
                    self.pinch_anchor_touch = None;
                    self.pinch_needs_baseline = false;
                }

                if self.drag_target.is_some() && self.touches.is_empty() {
                    // handle() needs the owner to route DragEnded and clears it after delivery.
                    events.push(UserEvent::DragEnded(
                        MouseButton::Other,
                        self.get_mouse_event_pos(touch.position),
                    ));
                }
                if let Some(tap_position) = tap_position {
                    events.push(UserEvent::Click(
                        MouseButton::Left,
                        self.get_mouse_event_pos(tap_position),
                    ));
                    if now.duration_since(self.last_click_time).unwrap_or_default()
                        < DBL_CLICK_TIMEOUT
                    {
                        events.push(UserEvent::DoubleClick(
                            MouseButton::Left,
                            self.get_mouse_event_pos(tap_position),
                        ));
                    }
                    self.last_click_time = now;
                }
                if self.touches.len() == 1 && self.touch_gesture_was_multitouch {
                    // A pinch moved the remaining finger away from its original press.
                    self.single_touch_needs_baseline = true;
                }
                if self.touches.is_empty() {
                    self.touch_gesture_was_multitouch = false;
                    self.single_touch_needs_baseline = false;
                }

                Some(events)
            }
        }
    }

    fn process_touch_moves(&mut self, moves: &[TouchEvent]) -> Option<Vec<UserEvent>> {
        if moves.is_empty() {
            return None;
        }

        let mut events = Vec::new();
        if self.touches.len() == 1 {
            let touch_info = &self.touches[0];
            let position = moves
                .iter()
                .rev()
                .find(|event| event.touch_id == touch_info.id)?
                .position;
            if self.single_touch_needs_baseline {
                self.single_touch_needs_baseline = false;
                self.touches[0].start_position = position;
                self.touches[0].prev_position = position;
                return Some(events);
            }
            let mut is_dragging = self.drag_target.is_some();
            if self.drag_target.is_none()
                && (position - touch_info.start_position).magnitude() > TOUCH_SLOP
            {
                events.push(UserEvent::DragStarted(
                    MouseButton::Other,
                    self.get_mouse_event_pos(touch_info.start_position),
                ));
                is_dragging = true;
            }
            if is_dragging {
                events.push(UserEvent::Drag(
                    MouseButton::Other,
                    position - touch_info.prev_position,
                    self.get_mouse_event_pos(position),
                ));
            }
            self.touches[0].prev_position = position;
        } else {
            let previous_positions = self
                .touches
                .iter()
                .map(|touch| touch.prev_position)
                .collect::<Vec<_>>();
            for movement in moves {
                if let Some(touch) = self
                    .touches
                    .iter_mut()
                    .find(|tracked| tracked.id == movement.touch_id)
                {
                    touch.prev_position = movement.position;
                }
            }

            if self.pinch_needs_baseline {
                self.pinch_needs_baseline = false;
                return Some(events);
            }

            if self.touches.len() == 2 {
                let previous_distance = (previous_positions[1] - previous_positions[0]).magnitude();
                let current_distance =
                    (self.touches[1].prev_position - self.touches[0].prev_position).magnitude();
                if previous_distance >= MIN_PINCH_DISTANCE && current_distance >= MIN_PINCH_DISTANCE
                {
                    let zoom = previous_distance / current_distance;
                    if zoom.is_finite() && zoom > 0.0 {
                        let current_positions =
                            [self.touches[0].prev_position, self.touches[1].prev_position];
                        let movement = [
                            (current_positions[0] - previous_positions[0]).magnitude(),
                            (current_positions[1] - previous_positions[1]).magnitude(),
                        ];
                        let (stationary, moving) = if movement[0] <= movement[1] {
                            (0, 1)
                        } else {
                            (1, 0)
                        };
                        let anchor = if let Some(anchor_id) = self.pinch_anchor_touch {
                            self.touches
                                .iter()
                                .find(|touch| touch.id == anchor_id)
                                .map(|touch| touch.prev_position)
                                .unwrap_or_else(|| {
                                    self.pinch_anchor_touch = None;
                                    midpoint(current_positions[0], current_positions[1])
                                })
                        } else if moves.len() == 1 {
                            let anchor_index = self
                                .touches
                                .iter()
                                .position(|touch| touch.id != moves[0].touch_id)
                                .unwrap_or(stationary);
                            self.pinch_anchor_touch = Some(self.touches[anchor_index].id);
                            current_positions[anchor_index]
                        } else if movement[stationary] <= movement[moving] * 0.35 {
                            current_positions[stationary]
                        } else {
                            midpoint(current_positions[0], current_positions[1])
                        };
                        events.push(UserEvent::Pinch { zoom, anchor });
                    }
                }
            }
        }

        Some(events)
    }

    fn get_mouse_event(&self) -> MouseEvent {
        self.get_mouse_event_pos(self.pointer_position)
    }

    fn get_mouse_event_pos(&self, screen_pointer_position: Point2) -> MouseEvent {
        MouseEvent {
            screen_pointer_position,
            buttons: self.buttons_state,
        }
    }
}

fn midpoint(first: Point2, second: Point2) -> Point2 {
    Point2::new(
        (first.x() + second.x()) * 0.5,
        (first.y() + second.y()) * 0.5,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::TouchEvent;

    #[test]
    fn release_near_press_produces_click() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::PointerMoved(Point2::new(100.0, 100.0)));
        processor.process(RawUserEvent::ButtonPressed(MouseButton::Left));
        processor.process(RawUserEvent::PointerMoved(Point2::new(101.0, 101.0)));

        let events = processor
            .process(RawUserEvent::ButtonReleased(MouseButton::Left))
            .expect("button release must produce events");

        assert!(
            events
                .iter()
                .any(|event| matches!(event, UserEvent::Click(..)))
        );
    }

    #[test]
    fn release_after_pointer_crosses_drag_threshold_does_not_click() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::PointerMoved(Point2::new(100.0, 100.0)));
        processor.process(RawUserEvent::ButtonPressed(MouseButton::Left));
        processor.process(RawUserEvent::PointerMoved(Point2::new(104.0, 100.0)));

        let events = processor
            .process(RawUserEvent::ButtonReleased(MouseButton::Left))
            .expect("button release must produce events");

        assert!(
            !events
                .iter()
                .any(|event| matches!(event, UserEvent::Click(..)))
        );
    }

    #[test]
    fn pointer_down_tracks_press_before_drag_and_clears_on_release() {
        let mut processor = EventProcessor::default();

        processor.process(RawUserEvent::ButtonPressed(MouseButton::Left));
        assert!(processor.is_pointer_down());
        assert!(!processor.is_dragging());

        processor.process(RawUserEvent::ButtonReleased(MouseButton::Left));
        assert!(!processor.is_pointer_down());
    }

    #[test]
    fn pinch_batches_both_fingers_into_one_stable_zoom() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(0.0, 0.0),
        }));
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 2,
            position: Point2::new(10.0, 0.0),
        }));

        processor.process(RawUserEvent::TouchMoveBatch(vec![
            TouchEvent {
                touch_id: 1,
                position: Point2::new(0.0, 0.0),
            },
            TouchEvent {
                touch_id: 2,
                position: Point2::new(10.0, 0.0),
            },
        ]));

        let events = processor
            .process(RawUserEvent::TouchMoveBatch(vec![
                TouchEvent {
                    touch_id: 1,
                    position: Point2::new(-1.0, 0.0),
                },
                TouchEvent {
                    touch_id: 2,
                    position: Point2::new(11.0, 0.0),
                },
            ]))
            .unwrap();

        assert_eq!(events.len(), 1);
        assert_pinch(&events, 10.0 / 12.0, 5.0);
    }

    #[test]
    fn parallel_two_finger_motion_does_not_change_zoom() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(0.0, 0.0),
        }));
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 2,
            position: Point2::new(10.0, 0.0),
        }));

        processor.process(RawUserEvent::TouchMoveBatch(vec![
            TouchEvent {
                touch_id: 1,
                position: Point2::new(0.0, 0.0),
            },
            TouchEvent {
                touch_id: 2,
                position: Point2::new(10.0, 0.0),
            },
        ]));

        let events = processor
            .process(RawUserEvent::TouchMoveBatch(vec![
                TouchEvent {
                    touch_id: 1,
                    position: Point2::new(2.0, 0.0),
                },
                TouchEvent {
                    touch_id: 2,
                    position: Point2::new(12.0, 0.0),
                },
            ]))
            .unwrap();

        assert_pinch(&events, 1.0, 7.0);
    }

    #[test]
    fn stationary_thumb_is_the_pinch_anchor() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(20.0, 30.0),
        }));
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 2,
            position: Point2::new(100.0, 30.0),
        }));

        processor.process(RawUserEvent::TouchMove(TouchEvent {
            touch_id: 2,
            position: Point2::new(100.0, 30.0),
        }));

        let events = processor
            .process(RawUserEvent::TouchMoveBatch(vec![TouchEvent {
                touch_id: 2,
                position: Point2::new(140.0, 30.0),
            }]))
            .unwrap();

        assert_pinch(&events, 80.0 / 120.0, 20.0);
    }

    #[test]
    fn unbatched_browser_pinch_keeps_the_same_anchor_touch() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(20.0, 30.0),
        }));
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 2,
            position: Point2::new(100.0, 30.0),
        }));

        processor.process(RawUserEvent::TouchMove(TouchEvent {
            touch_id: 2,
            position: Point2::new(100.0, 30.0),
        }));

        let second_finger = processor
            .process(RawUserEvent::TouchMove(TouchEvent {
                touch_id: 2,
                position: Point2::new(140.0, 30.0),
            }))
            .unwrap();
        assert_pinch(&second_finger, 80.0 / 120.0, 20.0);

        let first_finger = processor
            .process(RawUserEvent::TouchMove(TouchEvent {
                touch_id: 1,
                position: Point2::new(25.0, 30.0),
            }))
            .unwrap();
        assert_pinch(&first_finger, 120.0 / 115.0, 25.0);
    }

    #[test]
    fn direct_touch_tap_clicks_but_pinch_release_does_not() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(4.0, 5.0),
        }));
        let tap = processor
            .process(RawUserEvent::TouchEnd(TouchEvent {
                touch_id: 1,
                position: Point2::new(4.0, 5.0),
            }))
            .unwrap();
        assert!(
            tap.iter()
                .any(|event| matches!(event, UserEvent::Click(..)))
        );

        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(0.0, 0.0),
        }));
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 2,
            position: Point2::new(10.0, 0.0),
        }));
        processor.process(RawUserEvent::TouchEnd(TouchEvent {
            touch_id: 1,
            position: Point2::new(0.0, 0.0),
        }));
        let pinch_release = processor
            .process(RawUserEvent::TouchEnd(TouchEvent {
                touch_id: 2,
                position: Point2::new(10.0, 0.0),
            }))
            .unwrap();
        assert!(
            !pinch_release
                .iter()
                .any(|event| matches!(event, UserEvent::Click(..)))
        );
    }

    #[test]
    fn touch_jitter_does_not_pan_and_clicks_at_press_position() {
        let mut processor = EventProcessor::default();
        let press = Point2::new(40.0, 60.0);
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: press,
        }));

        let movement = processor
            .process(RawUserEvent::TouchMove(TouchEvent {
                touch_id: 1,
                position: Point2::new(46.0, 65.0),
            }))
            .unwrap();
        assert!(movement.is_empty());

        let release = processor
            .process(RawUserEvent::TouchEnd(TouchEvent {
                touch_id: 1,
                position: Point2::new(46.0, 65.0),
            }))
            .unwrap();
        let click = release
            .iter()
            .find_map(|event| match event {
                UserEvent::Click(_, click) => Some(click),
                _ => None,
            })
            .expect("touch jitter should remain a tap");
        assert_eq!(click.screen_pointer_position, press);
    }

    #[test]
    fn touch_crossing_slop_becomes_drag_and_not_click() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(10.0, 10.0),
        }));
        processor.process(RawUserEvent::TouchMove(TouchEvent {
            touch_id: 1,
            position: Point2::new(10.0, 10.0),
        }));

        let movement = processor
            .process(RawUserEvent::TouchMove(TouchEvent {
                touch_id: 1,
                position: Point2::new(21.0, 10.0),
            }))
            .unwrap();
        assert!(
            movement
                .iter()
                .any(|event| matches!(event, UserEvent::DragStarted(..)))
        );

        let release = processor
            .process(RawUserEvent::TouchEnd(TouchEvent {
                touch_id: 1,
                position: Point2::new(21.0, 10.0),
            }))
            .unwrap();
        assert!(
            !release
                .iter()
                .any(|event| matches!(event, UserEvent::Click(..)))
        );
    }

    #[test]
    fn first_web_touch_move_only_establishes_baseline() {
        let mut processor = EventProcessor::default();
        let press = Point2::new(10.0, 10.0);
        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: press,
        }));

        let baseline = processor
            .process(RawUserEvent::TouchMove(TouchEvent {
                touch_id: 1,
                position: Point2::new(30.0, 10.0),
            }))
            .unwrap();
        assert!(baseline.is_empty());

        let release = processor
            .process(RawUserEvent::TouchEnd(TouchEvent {
                touch_id: 1,
                position: Point2::new(30.0, 10.0),
            }))
            .unwrap();
        let click = release
            .iter()
            .find_map(|event| match event {
                UserEvent::Click(_, click) => Some(click),
                _ => None,
            })
            .expect("the initial WebView movement must remain a tap");
        assert_eq!(click.screen_pointer_position, press);
    }

    #[test]
    fn cancelled_pan_does_not_resume_on_hover_or_swallow_the_next_drag() {
        let mut processor = EventProcessor::default();
        processor.add_handler(crate::control::MapController::default());
        let mut map = crate::MapBuilder::default().with_latlon(59.4, 24.7).build();
        map.set_size(galileo_types::cartesian::Size::new(400.0, 800.0));
        let moved = |x| RawUserEvent::PointerMoved(Point2::new(x, 100.0));
        processor.handle(moved(10.0), &mut map);
        processor.handle(RawUserEvent::ButtonPressed(MouseButton::Left), &mut map);
        processor.handle(moved(40.0), &mut map);
        assert!(processor.is_dragging());
        let center = map.view().projected_position();
        processor.cancel_input();
        assert!(!processor.is_pointer_down());
        assert!(!processor.is_dragging());
        processor.handle(moved(80.0), &mut map);
        assert_eq!(map.view().projected_position(), center);
        processor.handle(RawUserEvent::ButtonPressed(MouseButton::Left), &mut map);
        processor.handle(moved(120.0), &mut map);
        processor.handle(RawUserEvent::ButtonReleased(MouseButton::Left), &mut map);
        assert_ne!(map.view().projected_position(), center);
        assert!(!processor.is_dragging());
    }

    #[test]
    fn direct_touch_cancels_synthesized_pointer_drag_state() {
        let mut processor = EventProcessor::default();
        processor.process(RawUserEvent::PointerMoved(Point2::new(10.0, 10.0)));
        processor.process(RawUserEvent::ButtonPressed(MouseButton::Left));
        assert!(processor.is_pointer_down());

        processor.process(RawUserEvent::TouchStart(TouchEvent {
            touch_id: 1,
            position: Point2::new(10.0, 10.0),
        }));
        assert!(!processor.is_pointer_down());

        processor.process(RawUserEvent::TouchEnd(TouchEvent {
            touch_id: 1,
            position: Point2::new(10.0, 10.0),
        }));
        let delayed_pointer_move = processor
            .process(RawUserEvent::PointerMoved(Point2::new(40.0, 10.0)))
            .unwrap();
        assert!(
            !delayed_pointer_move
                .iter()
                .any(|event| matches!(event, UserEvent::DragStarted(..) | UserEvent::Drag(..)))
        );
    }

    fn assert_pinch(events: &[UserEvent], zoom: f64, anchor_x: f64) {
        let UserEvent::Pinch {
            zoom: actual_zoom,
            anchor,
        } = &events[0]
        else {
            panic!("expected pinch event");
        };

        assert!((actual_zoom - zoom).abs() < f64::EPSILON);
        assert!((anchor.x() - anchor_x).abs() < f64::EPSILON);
    }
}
