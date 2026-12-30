import threading
import time
import types
import unittest
from unittest import mock

from modules.studio_queue import MAX_WAITING, Batch, StudioQueue
from modules.understanding import Understood


class Work(types.SimpleNamespace):
    def __init__(self, name, **more):
        super().__init__(**dict(name=name, yields=[], last_stop=False, processing=False, prepare=None, label=None) | more)


class TestQueue(unittest.TestCase):
    def setUp(self):
        self.log, self.gate = [], threading.Event()
        self.queue = StudioQueue(self.submit)

    def submit(self, work):
        def run():
            self.log.append(work.name)
            work.processing = True
            work.yields.append(['preview', (50, 'half', None)])
            self.gate.wait(5)
            for _ in range(200 if work.name == 'long' else 1):
                if work.last_stop:
                    break
                time.sleep(0.01)
            work.yields.append(['finish', [] if work.last_stop else [f'{work.name}.png']])
        threading.Thread(target=run, daemon=True).start()

    def add(self, *names, **more):
        return self.queue.add(Batch(names[0], [Work(x) for x in names], **more))

    def wait(self, ready=None, seconds=8):
        end = time.time() + seconds
        while (self.queue.active if ready is None else not ready()) and time.time() < end:
            time.sleep(0.01)
        self.assertTrue(time.time() < end, 'took too long')

    def names(self):
        return [path for path, _ in self.queue.shots()]

    def test_everything_runs_once_in_order_while_more_is_added(self):
        self.assertTrue(self.add('a', 'b'))
        self.assertFalse(self.add('c'))
        self.gate.set()
        self.assertFalse(self.add('d'))
        self.wait()
        self.assertEqual((self.log, self.names()), (['a', 'b', 'c', 'd'], ['a.png', 'b.png', 'c.png', 'd.png']))

    def test_what_was_understood_is_there_while_it_is_made_and_afterwards(self):
        read = lambda name: Understood(name, f'read {name}', again=([], None, {}))

        def submit(work):
            work.understood = {f'{work.name}.png': read(work.name)}
            work.yields += [['understood', read(work.name)]]
            threading.Thread(target=lambda: (self.gate.wait(5), work.yields.append(['finish', [f'{work.name}.png']])), daemon=True).start()
        self.queue._submit = submit
        self.add('a', 'b')
        self.wait(lambda: self.queue.state().reading == read('a'))
        self.assertEqual(self.queue.state().understood, {})
        self.gate.set()
        self.wait()
        self.assertEqual(self.queue.state().understood, {'a.png': read('a'), 'b.png': read('b')})
        self.assertTrue(all(x.again for x in self.queue.state().understood.values()))
        self.queue._submit = self.submit
        self.add('c')
        self.wait()
        # the tools still need it for the older pictures, but not the pictures that are kept for making a change again
        self.assertEqual((self.queue.state().understood, self.queue.state().reading), ({'a.png': read('a'), 'b.png': read('b')}, None))
        self.assertFalse(any(x.again for x in self.queue.state().understood.values()))

    def test_a_new_run_starts_with_an_empty_result(self):
        self.gate.set()
        self.add('a')
        self.wait()
        self.assertTrue(self.add('b'))
        self.wait()
        self.assertEqual(self.names(), ['b.png'])

    def test_reorder_and_remove(self):
        for name in 'abcd':
            self.add(name)
        self.wait(lambda: self.log)
        number = {x.title: x.id for x in self.queue.waiting}
        for command in (f'up:{number["d"]}', f'remove:{number["b"]}', f'down:{number["c"]}', f'up:{number["d"]}',
                        'up:99999', 'remove:', '', 'nonsense', None):
            self.queue.change(command)
        self.assertEqual([x.title for x in self.queue.waiting], ['d', 'c'])
        self.gate.set()
        self.wait()
        self.assertEqual(self.log, ['a', 'd', 'c'])

    def test_remove_all_keeps_the_running_one(self):
        self.add('a')
        self.add('b')
        self.wait(lambda: self.log)
        self.queue.change('clear:0')
        self.gate.set()
        self.wait()
        self.assertEqual(self.log, ['a'])

    def test_stop_ends_only_the_running_batch(self):
        self.gate.set()
        self.add('long', 'never')
        self.add('next')
        self.wait(lambda: self.log)
        self.queue.stop()
        self.wait()
        self.assertEqual((self.log, self.names()), (['long', 'next'], ['next.png']))

    def test_skip_goes_to_the_next_part(self):
        self.gate.set()
        self.add('long', 'b')
        self.wait(lambda: self.log)
        self.queue.skip()
        self.wait()
        self.assertEqual(self.names(), ['b.png'])

    def test_stop_and_skip_without_a_run_do_nothing(self):
        self.queue.stop()
        self.queue.skip()
        self.gate.set()
        self.add('a')
        self.wait()
        self.assertEqual(self.names(), ['a.png'])

    def test_put_together_pictures_come_first_and_files_are_kept_apart(self):
        def finish(results):
            self.assertEqual([paths for _, paths in results], [['a.png'], ['b.png']])
            return [('page.png', 'Page'), ('book.pdf', None)]

        self.gate.set()
        self.add('x')
        self.add('a', 'b', source='before', finish=finish)
        self.wait()
        self.assertEqual((self.names(), self.queue.files, self.queue.problems), (['x.png', 'page.png', 'a.png', 'b.png'], ['book.pdf'], []))
        self.assertEqual(self.queue.sources, {'a.png': 'before', 'b.png': 'before', 'page.png': 'before'})  # Remove background shows before and after too

    def test_a_failing_finish_does_not_stop_the_queue(self):
        self.gate.set()
        with mock.patch('traceback.print_exc'):
            self.add('a', finish=lambda results: 1 / 0)
            self.add('b')
            self.wait()
        self.assertEqual((self.names(), len(self.queue.problems)), (['a.png', 'b.png'], 1))

    def test_a_task_sees_the_pictures_before_it(self):
        seen = []
        self.gate.set()
        self.queue.add(Batch('t', [Work('a'), Work('b', prepare=lambda task, done: seen.append((task.name, done)))]))
        self.wait()
        self.assertEqual(seen, [('b', ['a.png'])])

    def test_a_batch_without_tasks_still_puts_things_together(self):
        self.queue.add(Batch('pages', [], finish=lambda results: [('page.png', 'Page')]))
        self.wait()
        state = self.queue.state()
        self.assertEqual((state.shots, state.active, state.number), ([('page.png', 'Page')], False, 1))

    def test_a_failing_preparation_is_reported_and_the_rest_goes_on(self):
        self.gate.set()
        added = threading.Event()  # without it the first run could be over before 'b' came, and 'b' would start a new one
        with mock.patch('traceback.print_exc'):
            self.queue.add(Batch('broken', [Work('a', prepare=lambda task, done: added.wait(5) and 1 / 0)]))
            self.add('b')
            added.set()
            self.wait()
        self.assertEqual((self.names(), len(self.queue.state().problems)), (['b.png'], 1))

    def test_the_queue_has_an_end(self):
        self.add('first')
        self.wait(lambda: self.log)
        for i in range(MAX_WAITING):
            self.add(str(i))
        with self.assertRaises(ValueError):
            self.add('too much')
        self.queue.change('clear:0')
        self.gate.set()
        self.wait()

    def test_adding_from_many_threads_loses_nothing(self):
        self.gate.set()
        threads = [threading.Thread(target=self.add, args=(str(i),)) for i in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.wait()
        self.assertEqual(sorted(self.log), sorted(map(str, range(20))))

    def repair(self, *steps, **more):
        """A repair hands back the untouched picture first, then the picture again after each part that was repaired."""
        task = Work('fix', repairs=True, **more)
        self.queue = StudioQueue(lambda work: work.yields.extend([['results', list(steps[:i])] for i in range(1, len(steps) + 1)] + [['finish', list(steps)]]))
        self.queue.add(Batch('fix', [task]))
        self.wait()
        return self.names(), self.queue.problems

    def test_a_repair_shows_only_the_finished_picture(self):
        self.assertEqual(self.repair('before', 'face.png', 'face and hands.png'), (['face and hands.png'], []))
        self.assertEqual(self.repair('before', 'face.png'), (['face.png'], []))

    def test_while_repairing_the_untouched_picture_is_not_a_result(self):
        task, seen = Work('fix', repairs=True), []
        self.queue = StudioQueue(lambda work: None)
        self.queue.add(Batch('fix', [task]))
        for steps in (['before'], ['before', 'face.png'], ['before', 'face.png', 'hands.png']):
            task.yields.append(['results', steps])
            self.wait(lambda: not task.yields)
            time.sleep(0.05)
            seen.append(self.names())
        task.yields.append(['finish', ['before', 'hands.png']])
        self.wait()
        self.assertEqual(seen, [[], ['face.png'], ['hands.png']])

    def test_nothing_to_repair_is_said(self):
        _, problems = self.repair('before')
        self.assertEqual(len(problems), 1)
        self.assertIn('Nothing to repair', problems[0])

    def test_a_stopped_repair_does_not_say_there_was_nothing(self):
        self.assertEqual(self.repair('before', last_stop='stop')[1], [])
        self.assertEqual(self.repair()[1], [])

    def test_titles_are_escaped(self):
        self.add('a')
        self.add('<b>x</b>')
        self.wait(lambda: self.log)
        self.assertIn('&lt;b&gt;x', self.queue.html())
        self.queue.change('clear:0')
        self.gate.set()
        self.wait()
        self.assertEqual(self.queue.html(), '')


if __name__ == '__main__':
    unittest.main()
