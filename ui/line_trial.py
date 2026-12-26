"""Single-click, supervised live walk with a separate global stop."""
from dataclasses import replace
from time import monotonic

from control.line_trial import LineTrial, observation_error
from control.safety import State
from .graphics import AMBER, WHITE
from .panels import badge, button


class TrialControls:
    def __init__(self, window):
        self.window = window
        self.page = page = window.line_page
        self.trial = None
        self.notice = ""
        self._session = None
        self.start = button("启动循迹实走", "primary", "play", WHITE)
        self.start.setToolTip("循迹到确认的白线终点后，按反馈低速直行收尾，预算 0.50 米。请预留空间，按空格或点击急停停车。")
        self.start.pressed.connect(window.setFocus)
        self.start.clicked.connect(self.start_walk)
        page.toggle.pressed.connect(lambda: self.stop("关闭视频"))
        page.run_row.insertWidget(page.run_row.count() - 1, self.start)
        self.start.setEnabled(False)
        self.start.hide()

    def _live(self, *, ending=False):
        w, p = self.window, self.page
        c = w.controller
        v = getattr(c.client, "video", None)
        return (w.pages.currentWidget() is p and not w.retiring and not w.closing
                and not w.reconnect_pending and c.client.real and c.client.connected
                and c.state in (State.LOCKED, State.STARTING, State.MOVING)
                and v is not None and v.available and v.enabled
                and p.stream is v and p.generation == v.generation
                and p.live_mode and p.replay_source is None and p.preview_source is None
                and p.video_path is None and (ending or p.live_sample == (v, v.generation)))

    def _blocked(self, now, keys):
        c, p = self.window.controller, self.page
        if not self._live():
            return "请在左图识别区内点击目标线，核对右图的绿色轨迹。"
        if c.authorized or c.state != State.LOCKED:
            return "手动驾驶中，请松开运动键并等待停稳。"
        if keys or self.window.stop_button.isDown():
            return "请松开按键后再启动实走。"
        if c.client.stopping or c.client.feedback_missing or not c.client.ready_to_arm():
            return "等待稳定静止和新鲜速度反馈。"
        guard = c.client.avoidance
        if guard.enabled is not True:
            return "原生避障未开启或状态未知，暂不能实走。"
        if guard.action or ((guard.claimed or guard.wanted) and not (c.manual_control and guard.ready)):
            return "等待避障操作完成。"
        if p.source.result is not p.tracker.result or p.valid_count < 3:
            return f"等待连续识别标线 · {min(p.valid_count, 3)} / 3 帧"
        return observation_error(p.tracker, p.stream, now)

    def start_walk(self):
        if self.trial is not None:
            return
        w, p = self.window, self.page
        now = monotonic()
        if not w.foreground() or w.input_pause(now):
            return
        self.notice = self._blocked(now, w.keyboard.read())
        if self.notice:
            return
        try:
            trial = LineTrial(w.controller.client, p.tracker, now)
            if not w.controller.start_following(trial, now):
                raise ValueError("接管条件变化，请检查避障和静止状态。")
        except ValueError as exc:
            self.notice = str(exc)
            return
        self.trial = trial
        self.start.setEnabled(False)
        self._enable_settings(False)
        p.plot.samples.clear()
        p.plot.update()
        p.source.turn_limit = trial.config.turn_limit
        self.render(now, set())

    def _enable_settings(self, enabled):
        p = self.page
        for item in (p.trapezoid, p.roi_top, p.tolerance, p.source):
            item.setEnabled(enabled)

    def stop(self, reason):
        # A stop between mouse press and release must cancel the unfinished click.
        self.start.setDown(False)
        trial, self.trial = self.trial, None
        if trial is None:
            return
        c = self.window.controller
        if c.following is trial:
            c.lock(reason)
        trial.closed = True
        self.page.source.target = None
        self.page.source.update()
        self._enable_settings(True)
        self.start.setEnabled(False)
        kind = "实走结束" if trial.walk_started is not None else "启动已取消"
        self.notice = f"{kind} · {reason}"
        if trial.finish is not None:
            self.page.mask.held_end = False
            self.page.mask.update()
            self.notice += f" · 收尾反馈里程 {trial.finish.distance:.3f} m"
            self.page._white_loss_reason = "收尾已结束，请在当前原图重新点选白线"
        self.window.log("INFO", self.notice + " · " + trial.metrics.summary(monotonic()))

    def tick(self, now, keys, focused):
        t, c, p = self.trial, self.window.controller, self.page
        result = p.tracker.result
        ending = p.tracker.lost and result is not None and result.confirmed_end
        if p.tracker.lost and not ending:
            if p.tracker.result is not None:
                # The early lost check bypasses LineTrial.check(). Keep its last
                # fresh invalid sample in the report; add() already de-duplicates.
                t.metrics.add(p.tracker.result, now)
            self.stop(p.tracker.result.message if p.tracker.result else "白线跟踪中断，请重新点选")
            return
        if not self._live(ending=ending) or c.client is not t.client or p.tracker is not t.tracker:
            self.stop("实机视频源变化")
            return
        if c.following is not t:
            self.stop("控制器已结束实走")
            return
        entering = t.finish is None and ending
        c.tick(now, keys, focused)
        if c.following is not t:
            self.stop(c.fault_reason or c.last_lock_reason or "控制器已结束实走")
        elif t.walk_started is not None:
            if entering:
                p.mask.held_end = True
                p.mask.update()
                badge(p.status, "里程收尾", AMBER)
                p.reason.setText("已确认白线终点，按速度反馈低速直行")
            if entering or ((ending or result and result.approaching_end)
                            and (t.last_report is None or now - t.last_report >= .25)):
                phase = (f"里程收尾 · 已行 {t.finish.distance:.3f} m" if t.finish else "接近断点")
                end_y = result.end_y if ending else result.track.endpoint_y
                self.window.log("INFO", f"{phase} · 端点 {end_y:.1%} · 目标前进 {c.target.vx:.2f} m/s"
                                f" · 反馈前进 {c.measured.vx:.2f} m/s")
                t.last_report = now
            p.source.target = c.target
            if not p.plot.samples or now - p.plot.samples[-1][0] >= .05:
                p.plot.samples.append((now, c.target.vx, c.target.yaw))
                p.plot.update()
                p.source.update()

    def render(self, now, keys):
        p, c, t = self.page, self.window.controller, self.trial
        session = (p.stream, p.generation) if p.live_mode else None
        if session != self._session:
            self._session, self.notice = session, ""
        self.start.setVisible(p.live_mode)
        if not p.live_mode:
            self.start.setEnabled(False)
            return
        # Preview the chosen console limits without replacing the tracker's
        # immutable selection or publishing an actual motion command.
        forward, turn = ((t.config.speed, t.config.turn_limit) if t and t.config
                         else (c.speeds.forward, c.speeds.turn))
        if (p.source.config.speed, p.source.config.turn_limit) != (forward, turn):
            p.source.config = replace(p.source.config, speed=forward, turn_limit=turn)
            if p.mask.guidance is not None:
                p._set_guidance(p.source.result)
        blocked = self._blocked(now, keys) if not t else ""
        self.start.setEnabled(t is None and not blocked)
        if t and t.finish is not None:
            done = t.finish.distance
            msg = (f"里程收尾 · 反馈累计 {done:.2f} / {t.finish.TARGET_DISTANCE:.2f} m · "
                   f"目标前进 {c.target.vx:.2f} m/s · 按空格或点击急停")
            p.metrics.setText(f"反馈前进 {c.measured.vx:.2f} m/s · 预留制动距离")
        elif t and t.walk_started is not None:
            elapsed = now - t.walk_started
            result = p.tracker.result
            approaching = result is not None and result.approaching_end
            msg = (f"{'接近断点 · ' if approaching else ''}已实走 {elapsed:.1f} 秒 · 目标前进 {c.target.vx:.2f} m/s · "
                   f"转向 {c.target.yaw:+.2f} rad/s · 按空格或点击急停")
        elif t:
            msg = f"正在接管避障控制，成功后按 {c.gear} 档持续循迹。点击急停可取消。"
        elif c.authorized:
            msg = "手动驾驶中，松开运动键即停车。" if c.active else "正在申请手动驾驶控制权，松开运动键可取消。"
        else:
            ready = f"{c.gear} 档 · 前进 {c.speeds.forward:.2f} m/s · 转向 {c.speeds.turn:.2f} rad/s"
            ready += (" · 确认白线终点后低速收尾，最多 0.50 m" if p.tracker.config.anchor else
                      " · 持续运行，请及时停车")
            msg = blocked or ready
            if self.notice:
                msg = f"{self.notice}  |  {msg}"
        if p.replay_status.text() != msg:
            p.replay_status.setText(msg)
