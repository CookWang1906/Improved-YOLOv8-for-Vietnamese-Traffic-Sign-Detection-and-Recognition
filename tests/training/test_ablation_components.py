import unittest
from types import SimpleNamespace

import torch

from src.training.augmentations import random_gaussian_blur
from src.training.train_p2 import (
    BlurP2DetectionTrainer,
    BlurWiseIoUP2DetectionTrainer,
    WiseIoUV3DetectionTrainer,
    select_trainer,
)
from src.training.wise_iou import WiseIoUV3BboxLoss, WiseIoUV3Scaler


class GaussianBlurTests(unittest.TestCase):
    def test_blur_preserves_shape_and_softens_an_impulse(self):
        image = torch.zeros((1, 1, 9, 9))
        image[0, 0, 4, 4] = 1.0
        original = image.clone()

        blurred = random_gaussian_blur(
            image,
            probability=1.0,
            kernel_size=5,
            sigma_range=(1.0, 1.0),
        )

        self.assertEqual(blurred.shape, image.shape)
        self.assertTrue(torch.equal(image, original))
        self.assertLess(blurred[0, 0, 4, 4], 1.0)
        self.assertGreater(blurred[0, 0, 4, 5], 0.0)

    def test_zero_probability_returns_images_unchanged(self):
        image = torch.rand((2, 3, 12, 12))

        result = random_gaussian_blur(image, probability=0.0)

        self.assertIs(result, image)

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            random_gaussian_blur(torch.zeros((1, 3, 12, 12)), probability=1.1)


class WiseIoULossTests(unittest.TestCase):
    def test_v3_gain_is_one_at_its_focusing_peak_and_updates_running_mean(self):
        running_mean = torch.tensor(1.0)
        scaler = WiseIoUV3Scaler(running_mean, momentum=0.1, alpha=1.9, delta=3.0)

        peak_gain = scaler.gain(torch.tensor([3.0]), update=False)
        updated_gain = scaler.gain(torch.tensor([2.0]), update=True)

        self.assertTrue(torch.allclose(peak_gain, torch.ones_like(peak_gain)))
        self.assertAlmostEqual(running_mean.item(), 1.1, places=6)
        self.assertTrue(torch.isfinite(updated_gain).all())

    def test_bbox_loss_is_finite_and_backpropagates(self):
        model = SimpleNamespace(training=True, wiou_iou_mean=torch.tensor(1.0))
        criterion = WiseIoUV3BboxLoss(reg_max=1, model=model)
        pred_dist = torch.full((1, 2, 4), 0.1, requires_grad=True)
        pred_bboxes = torch.tensor(
            [[[1.0, 1.0, 5.0, 5.0], [2.0, 2.0, 6.0, 6.0]]],
            requires_grad=True,
        )
        anchor_points = torch.tensor([[3.0, 3.0], [4.0, 4.0]])
        target_bboxes = torch.tensor([[[1.5, 1.5, 5.5, 5.5], [1.0, 1.0, 5.0, 5.0]]])
        target_scores = torch.ones((1, 2, 1))
        target_scores_sum = target_scores.sum()
        fg_mask = torch.ones((1, 2), dtype=torch.bool)

        loss_iou, loss_dfl = criterion(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz=torch.tensor([16.0, 16.0]),
            stride=torch.ones((1, 2, 1)),
        )
        (loss_iou + loss_dfl).backward()

        self.assertTrue(torch.isfinite(loss_iou))
        self.assertTrue(torch.isfinite(loss_dfl))
        self.assertIsNotNone(pred_dist.grad)
        self.assertTrue(torch.isfinite(pred_dist.grad).all())
        self.assertNotEqual(model.wiou_iou_mean.item(), 1.0)


class AblationTrainerSelectionTests(unittest.TestCase):
    def test_flags_select_expected_trainer_without_instantiating_a_model(self):
        self.assertIsNone(select_trainer(blur=False, wise_iou=False))
        self.assertIs(select_trainer(blur=True, wise_iou=False), BlurP2DetectionTrainer)
        self.assertIs(select_trainer(blur=False, wise_iou=True), WiseIoUV3DetectionTrainer)
        self.assertIs(select_trainer(blur=True, wise_iou=True), BlurWiseIoUP2DetectionTrainer)


if __name__ == "__main__":
    unittest.main()

